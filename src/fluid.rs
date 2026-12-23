use crate::DENSITY_DECAY;
use ocl::{Buffer, Kernel, MemFlags, ProQue};

const KERNEL_SRC: &str = include_str!("../kernels/lin_solve.cl");

pub fn ix(x: usize, y: usize, n: usize) -> usize {
    x + y * (n + 2)
}

#[derive(Clone, Copy)]
pub struct Circle {
    pub x: f32,
    pub y: f32,
    pub r: f32,
}

fn build_mask(n: usize, c: Circle) -> Vec<i32> {
    let mut mask = vec![0i32; (n + 2) * (n + 2)];
    for j in 1..=n {
        for i in 1..=n {
            let (dx, dy) = (i as f32 - c.x, j as f32 - c.y);
            if dx * dx + dy * dy <= c.r * c.r {
                mask[ix(i, j, n)] = 1;
            }
        }
    }
    mask
}

const DIFFUSE_ITERS: usize = 4;
const DIFFUSE_SKIP_BELOW: f32 = 1.0e-3;
const DIFFUSE_HALF_ITERS_BELOW: f32 = 0.1;
const OBSTACLE_RADIUS_FRAC: f32 = 0.125;
const OBSTACLE_START_FRAC: (f32, f32) = (0.5, 0.5);
const DYE_BAND_WIDTH: f32 = 6.0;
const PROJECT_ITERS: usize = 20;

pub struct Fluid {
    n: usize,
    dt: f32,
    diffusion_rate: f32,
    viscosity: f32,
    u: Buffer<f32>,
    v: Buffer<f32>,
    u_prev: Buffer<f32>,
    v_prev: Buffer<f32>,
    pub dens_host: Vec<f32>,
    pub solid_host: Vec<i32>,
    pub obstacle: Circle,
    solid: Buffer<i32>,
    dens: Buffer<f32>,
    dens_prev: Buffer<f32>,
    _pro_que: ProQue,
    k_inject: Kernel,
    k_lin: Kernel,
    k_advect: Kernel,
    k_proj1: Kernel,
    k_proj2: Kernel,
    k_bounds: Kernel,
    k_decay: Kernel,
    k_push: Kernel,
    pub obstacle_vel: (f32, f32),
}

impl Fluid {
    pub fn new(n: usize, diffusion_rate: f32, viscosity: f32, dt: f32) -> ocl::Result<Self> {
        if n % 2 != 0 {
            return Err(ocl::Error::from("grid size must be even for the red-black solver"));
        }
        let size = (n + 2) * (n + 2);
        let pro_que = ProQue::builder().src(KERNEL_SRC).dims(n * n).build()?;

        let create_buf = || -> ocl::Result<Buffer<f32>> { Buffer::<f32>::builder()
            .queue(pro_que.queue().clone())
            .flags(MemFlags::new().read_write())
            .len(size)
            .fill_val(0.0)
            .build() };

        let obstacle = Circle {
            x: 1.0 + (n as f32 - 1.0) * OBSTACLE_START_FRAC.0,
            y: 1.0 + (n as f32 - 1.0) * OBSTACLE_START_FRAC.1,
            r: n as f32 * OBSTACLE_RADIUS_FRAC,
        };
        let solid_host = build_mask(n, obstacle);
        let solid = Buffer::<i32>::builder()
            .queue(pro_que.queue().clone())
            .flags(MemFlags::new().read_only())
            .len(size)
            .copy_host_slice(&solid_host)
            .build()?;

        let nb = None::<&Buffer<f32>>;
        let n_i = n as i32;

        let k_inject = pro_que.kernel_builder("inject_fluid_kernel")
            .arg(n_i)
            .arg_named("mx", 0i32).arg_named("my", 0i32)
            .arg_named("radius", 0.0f32).arg_named("density", 0.0f32)
            .arg_named("fx", 0.0f32).arg_named("fy", 0.0f32)
            .arg_named("dens", nb).arg_named("u", nb).arg_named("v", nb)
            .arg(&solid)
            .build()?;

        let k_lin = pro_que.kernel_builder("lin_solve_iter")
            .global_work_size(n * n / 2)
            .arg(n_i).arg_named("x", nb).arg_named("x0", nb)
            .arg_named("a", 0.0f32).arg_named("c", 1.0f32)
            .arg_named("B", 0i32).arg_named("color", 0i32)
            .arg(&solid)
            .build()?;

        let k_advect = pro_que.kernel_builder("advect_kernel")
            .arg(n_i).arg_named("dt", dt)
            .arg_named("d", nb).arg_named("d0", nb)
            .arg_named("u", nb).arg_named("v", nb)
            .arg(&solid)
            .build()?;

        let k_proj1 = pro_que.kernel_builder("project_step1")
            .arg(n_i)
            .arg_named("u", nb).arg_named("v", nb)
            .arg_named("p", nb).arg_named("div", nb)
            .arg(&solid)
            .arg_named("ous", 0.0f32).arg_named("ovs", 0.0f32)
            .build()?;

        let k_proj2 = pro_que.kernel_builder("project_step2")
            .arg(n_i)
            .arg_named("u", nb).arg_named("v", nb).arg_named("p", nb)
            .arg(&solid)
            .build()?;

        let k_bounds = pro_que.kernel_builder("set_bounds_kernel")
            .global_work_size(n)
            .arg(n_i).arg_named("B", 0i32).arg_named("x", nb)
            .build()?;

        let k_decay = pro_que.kernel_builder("decay_kernel")
            .global_work_size(size)
            .arg(size as i32).arg_named("dens", nb).arg_named("decay", DENSITY_DECAY)
            .build()?;

        let k_push = pro_que.kernel_builder("obstacle_dye_kernel")
            .arg(n_i)
            .arg_named("cx", 0.0f32).arg_named("cy", 0.0f32)
            .arg_named("r", 0.0f32).arg_named("band", DYE_BAND_WIDTH)
            .arg_named("dye", 0.0f32)
            .arg_named("dens", nb)
            .arg(&solid)
            .build()?;

        Ok(Self {
            n, dt, diffusion_rate, viscosity,
            u: create_buf()?, v: create_buf()?,
            u_prev: create_buf()?, v_prev: create_buf()?,
            dens_host: vec![0.0; size],
            solid_host,
            obstacle,
            solid,
            dens: create_buf()?, dens_prev: create_buf()?,
            _pro_que: pro_que,
            obstacle_vel: (0.0, 0.0),
            k_inject, k_lin, k_advect, k_proj1, k_proj2, k_bounds, k_decay, k_push,
        })
    }

    pub fn apply_mouse_force(&mut self, mx: usize, my: usize, brush_radius: f32, density: f32, fx: f32, fy: f32) -> ocl::Result<()> {
        let k = &self.k_inject;
        k.set_arg("mx", mx as i32)?;
        k.set_arg("my", my as i32)?;
        k.set_arg("radius", brush_radius)?;
        k.set_arg("density", density)?;
        k.set_arg("fx", fx)?;
        k.set_arg("fy", fy)?;
        k.set_arg("dens", &self.dens)?;
        k.set_arg("u", &self.u)?;
        k.set_arg("v", &self.v)?;
        unsafe { k.enq()?; }
        Ok(())
    }

    pub fn reset(&mut self) -> ocl::Result<()> {
        for buf in [&self.u, &self.v, &self.u_prev, &self.v_prev, &self.dens, &self.dens_prev] {
            buf.cmd().fill(0.0f32, None).enq()?;
        }
        self.dens_host.fill(0.0);
        Ok(())
    }

    pub fn set_obstacle_pos(&mut self, x: f32, y: f32) -> ocl::Result<()> {
        let n = self.n as f32;
        let r = self.obstacle.r;
        self.obstacle.x = x.clamp(r + 1.0, n - r);
        self.obstacle.y = y.clamp(r + 1.0, n - r);
        let old = std::mem::replace(&mut self.solid_host, build_mask(self.n, self.obstacle));
        self.solid.write(&self.solid_host).enq()?;

        let freed: Vec<usize> = (0..old.len())
            .filter(|&k| old[k] != 0 && self.solid_host[k] == 0)
            .collect();
        if !freed.is_empty() {
            self.fill_freed(&freed)?;
        }
        Ok(())
    }

    fn fill_freed(&mut self, freed: &[usize]) -> ocl::Result<()> {
        let stride = self.n + 2;
        let size = stride * stride;
        let mut is_freed = vec![false; size];
        for &k in freed { is_freed[k] = true; }
        let mut known = vec![false; size];

        let mut fields: Vec<Vec<f32>> = [&self.dens, &self.u, &self.v].iter().map(|b| -> ocl::Result<Vec<f32>> {
            let mut h = vec![0.0f32; size];
            b.read(&mut h).enq()?;
            Ok(h)
        }).collect::<ocl::Result<_>>()?;

        let mut remaining: Vec<usize> = freed.to_vec();
        while !remaining.is_empty() {
            let mut filled = Vec::new();
            for &k in &remaining {
                let nbrs = [k - 1, k + 1, k - stride, k + stride];
                let good: Vec<usize> = nbrs.iter().copied()
                    .filter(|&m| self.solid_host[m] == 0 && (!is_freed[m] || known[m]))
                    .collect();
                if !good.is_empty() {
                    for f in fields.iter_mut() {
                        let avg = good.iter().map(|&m| f[m]).sum::<f32>() / good.len() as f32;
                        f[k] = avg;
                    }
                    filled.push(k);
                }
            }
            if filled.is_empty() { break; }
            for &k in &filled { known[k] = true; }
            remaining.retain(|k| !known[*k]);
        }

        self.dens.write(&fields[0]).enq()?;
        self.u.write(&fields[1]).enq()?;
        self.v.write(&fields[2]).enq()?;
        Ok(())
    }

    pub fn stir_dye(&mut self, dye: f32) -> ocl::Result<()> {
        let k = &self.k_push;
        let c = self.obstacle;
        k.set_arg("cx", c.x)?;
        k.set_arg("cy", c.y)?;
        k.set_arg("r", c.r)?;
        k.set_arg("dye", dye)?;
        k.set_arg("dens", &self.dens)?;
        unsafe { k.enq()?; }
        Ok(())
    }

    pub fn step(&mut self, dt: f32, dt_ref: f32) -> ocl::Result<()> {
        self.dt = dt;
        std::mem::swap(&mut self.u, &mut self.u_prev);
        std::mem::swap(&mut self.v, &mut self.v_prev);
        self.diffuse(1, &self.u, &self.u_prev, self.viscosity)?;
        self.diffuse(2, &self.v, &self.v_prev, self.viscosity)?;
        self.project()?;

        std::mem::swap(&mut self.u, &mut self.u_prev);
        std::mem::swap(&mut self.v, &mut self.v_prev);
        self.advect(1, &self.u, &self.u_prev, &self.u_prev, &self.v_prev)?;
        self.advect(2, &self.v, &self.v_prev, &self.u_prev, &self.v_prev)?;
        self.project()?;

        std::mem::swap(&mut self.dens, &mut self.dens_prev);
        self.diffuse(0, &self.dens, &self.dens_prev, self.diffusion_rate)?;
        std::mem::swap(&mut self.dens, &mut self.dens_prev);
        self.advect(0, &self.dens, &self.dens_prev, &self.u, &self.v)?;

        self.k_decay.set_arg("dens", &self.dens)?;
        self.k_decay.set_arg("decay", DENSITY_DECAY.powf(dt / dt_ref))?;
        unsafe { self.k_decay.enq()?; }

        self.dens.read(&mut self.dens_host).enq()?;
        Ok(())
    }

    fn diffuse(&self, b: u32, x: &Buffer<f32>, x0: &Buffer<f32>, rate: f32) -> ocl::Result<()> {
        let a = self.dt * rate * (self.n as f32).powi(2);
        if a < DIFFUSE_SKIP_BELOW {
            x0.copy(x, None, None).enq()?;
            self.set_bounds(b, x)?;
        } else {
            let iters = if a < DIFFUSE_HALF_ITERS_BELOW { DIFFUSE_ITERS / 2 } else { DIFFUSE_ITERS };
            self.lin_solve(b, x, x0, a, 1.0 + 4.0 * a, iters)?;
        }
        Ok(())
    }

    fn lin_solve(&self, b: u32, x: &Buffer<f32>, x0: &Buffer<f32>, a: f32, c: f32, iters: usize) -> ocl::Result<()> {
        let k = &self.k_lin;
        k.set_arg("x", x)?;
        k.set_arg("x0", x0)?;
        k.set_arg("a", a)?;
        k.set_arg("c", c)?;
        k.set_arg("B", b as i32)?;
        for _ in 0..iters {
            for color in 0..2i32 {
                k.set_arg("color", color)?;
                unsafe { k.enq()?; }
            }
        }
        self.set_bounds(b, x)?;
        Ok(())
    }

    fn advect(&self, b: u32, d: &Buffer<f32>, d0: &Buffer<f32>, u: &Buffer<f32>, v: &Buffer<f32>) -> ocl::Result<()> {
        let k = &self.k_advect;
        k.set_arg("dt", self.dt)?;
        k.set_arg("d", d)?;
        k.set_arg("d0", d0)?;
        k.set_arg("u", u)?;
        k.set_arg("v", v)?;
        unsafe { k.enq()?; }
        self.set_bounds(b, d)?;
        Ok(())
    }

    fn project(&mut self) -> ocl::Result<()> {
        let div = &self.u_prev;
        let p = &self.v_prev;

        let k1 = &self.k_proj1;
        k1.set_arg("u", &self.u)?;
        k1.set_arg("v", &self.v)?;
        k1.set_arg("p", p)?;
        k1.set_arg("div", div)?;
        k1.set_arg("ous", self.obstacle_vel.0)?;
        k1.set_arg("ovs", self.obstacle_vel.1)?;
        unsafe { k1.enq()?; }

        self.lin_solve(0, p, div, 1.0, 4.0, PROJECT_ITERS)?;

        let k2 = &self.k_proj2;
        k2.set_arg("u", &self.u)?;
        k2.set_arg("v", &self.v)?;
        k2.set_arg("p", p)?;
        unsafe { k2.enq()?; }
        self.set_bounds(1, &self.u)?;
        self.set_bounds(2, &self.v)?;
        Ok(())
    }

    fn set_bounds(&self, b: u32, x: &Buffer<f32>) -> ocl::Result<()> {
        let k = &self.k_bounds;
        k.set_arg("B", b as i32)?;
        k.set_arg("x", x)?;
        unsafe { k.enq()?; }
        Ok(())
    }
}
