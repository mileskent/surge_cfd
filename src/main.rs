/*
    Surge CFD by Miles Kent

    Dynamics based on https://www.dgp.toronto.edu/public_user/stam/reality/Research/pdf/GDC03.pdf
    Used to showcase OpenCL + Rust
*/

use macroquad::prelude::*;
mod fluid; use fluid::*;

const WIDTH: u32 = 800;
const HEIGHT: u32 = 800;
const GRID_WIDTH: usize = 200;
const GRID_HEIGHT: usize = GRID_WIDTH;
const MARGIN: f32 = 0.0;
const DT: f32 = 0.1;
const VISCOSITY: f32 = 0.00001;
const DIFFUSION: f32 = 0.0000001;
pub const DENSITY_DECAY: f32 = 0.99;
const DENSITY_DISPLAY_MAX: f32 = 1000.0;
const MAX_FORCE: f32 = 1.0;
const MOUSE_PUSH_GAIN: f32 = 1.0;
const OBSTACLE_PUSH_GAIN: f32 = 1.0;
const OBSTACLE_DYE: f32 = 100.0;
const VSYNC: bool = false;
const BRUSH_RADIUS: f32 = 8.0;
const BRUSH_DENSITY: f32 = 100.0;
const OBSTACLE_VEL_SMOOTHING_RATE: f32 = 40.0;

fn window_conf() -> Conf {
    Conf {
        window_title: "Surge".to_owned(),
        window_width: WIDTH as i32,
        window_height: HEIGHT as i32,
        window_resizable: false,
        platform: macroquad::miniquad::conf::Platform {
            swap_interval: if VSYNC { None } else { Some(0) },
            ..Default::default()
        },
        ..Default::default()
    }
}

const GRADIENT: [(f32, [f32; 3]); 10] = [
    (0.00, [0.00, 0.00, 0.00]), // black
    (0.12, [0.00, 0.00, 0.45]), // dark blue
    (0.25, [0.00, 0.20, 1.00]), // blue
    (0.37, [0.00, 0.85, 0.90]), // cyan
    (0.50, [0.00, 0.80, 0.20]), // green
    (0.62, [1.00, 0.95, 0.00]), // yellow
    (0.74, [1.00, 0.55, 0.00]), // orange
    (0.84, [0.90, 0.05, 0.05]), // red
    (0.92, [0.90, 0.17, 0.31]), // amaranth
    (1.00, [0.44, 0.05, 0.16]), // dark amaranth
];

fn density_to_color(density: f32) -> Color {
    let t = (density.max(0.0).ln_1p() / DENSITY_DISPLAY_MAX.ln_1p()).clamp(0.0, 1.0);
    for w in GRADIENT.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if t <= t1 {
            let f = (t - t0) / (t1 - t0);
            return Color::new(
                c0[0] + (c1[0] - c0[0]) * f,
                c0[1] + (c1[1] - c0[1]) * f,
                c0[2] + (c1[2] - c0[2]) * f,
                1.0,
            );
        }
    }
    let c = GRADIENT[GRADIENT.len() - 1].1;
    Color::new(c[0], c[1], c[2], 1.0)
}

#[macroquad::main(window_conf)]
async fn main() {
    if let Err(e) = run().await {
        eprintln!("surge-cfd: {e}");
        std::process::exit(1);
    }
}

async fn run() -> ocl::Result<()> {
    let mut fluid = Fluid::new(GRID_WIDTH, DIFFUSION, VISCOSITY, DT)?;
    let mut last_mouse = mouse_position();
    let mut drag: Option<(f32, f32)> = None;
    let mut obstacle_vel = (0.0f32, 0.0f32);

    let mut image = Image::gen_image_color(GRID_WIDTH as u16, GRID_HEIGHT as u16, BLACK);
    let texture = Texture2D::from_image(&image);
    texture.set_filter(FilterMode::Linear);
    
    loop {
        let frame_scale = (get_frame_time() * 60.0).min(3.0);
        let side = (screen_width().min(screen_height()) - 2.0 * MARGIN).max(1.0);
        let ox = (screen_width() - side) / 2.0;
        let oy = (screen_height() - side) / 2.0;
        let cell = side / GRID_WIDTH as f32;
        let curr_mouse = mouse_position();
        
        let mgx = (curr_mouse.0 - ox) / cell + 0.5;
        let mgy = (curr_mouse.1 - oy) / cell + 0.5;

        if is_mouse_button_pressed(MouseButton::Left) {
            let c = fluid.obstacle;
            let (dx, dy) = (mgx - c.x, mgy - c.y);
            if dx * dx + dy * dy <= c.r * c.r {
                drag = Some((dx, dy));
            }
        }
        if !is_mouse_button_down(MouseButton::Left) {
            drag = None;
        }
        let mut raw_vel = (0.0f32, 0.0f32);
        if let Some((ox_, oy_)) = drag {
            let old = fluid.obstacle;
            fluid.set_obstacle_pos(mgx - ox_, mgy - oy_)?;
            let new = fluid.obstacle;
            let (mx, my) = (new.x - old.x, new.y - old.y);
            if mx != 0.0 || my != 0.0 {
                let t = DT * frame_scale * GRID_WIDTH as f32;
                let vx = (mx / t * OBSTACLE_PUSH_GAIN).clamp(-MAX_FORCE, MAX_FORCE);
                let vy = (my / t * OBSTACLE_PUSH_GAIN).clamp(-MAX_FORCE, MAX_FORCE);
                raw_vel = (vx, vy);
            }
        }
        let alpha = 1.0 - (-get_frame_time() * OBSTACLE_VEL_SMOOTHING_RATE).exp();
        obstacle_vel.0 += (raw_vel.0 - obstacle_vel.0) * alpha;
        obstacle_vel.1 += (raw_vel.1 - obstacle_vel.1) * alpha;
        fluid.obstacle_vel = obstacle_vel;
        let speed = (obstacle_vel.0 * obstacle_vel.0 + obstacle_vel.1 * obstacle_vel.1).sqrt();
        if drag.is_some() && speed > 1.0e-3 {
            fluid.stir_dye(OBSTACLE_DYE * speed * frame_scale)?;
        }

        if drag.is_none() && is_mouse_button_down(MouseButton::Left) {
            let fx = (curr_mouse.0 - ox) / cell;
            let fy = (curr_mouse.1 - oy) / cell;
            let inside = fx >= 0.0 && fy >= 0.0;
            let gx = fx.max(0.0) as usize + 1;
            let gy = fy.max(0.0) as usize + 1;

            if inside && gx <= GRID_WIDTH && gy <= GRID_HEIGHT {
                let t = DT * frame_scale * GRID_WIDTH as f32;
                let vx = (curr_mouse.0 - last_mouse.0) / cell / t * MOUSE_PUSH_GAIN;
                let vy = (curr_mouse.1 - last_mouse.1) / cell / t * MOUSE_PUSH_GAIN;
                
                fluid.apply_mouse_force(
                    gx, gy, 
                    BRUSH_RADIUS,
                    BRUSH_DENSITY * frame_scale,
                    vx.clamp(-MAX_FORCE, MAX_FORCE),
                    vy.clamp(-MAX_FORCE, MAX_FORCE)
                )?;
            }
        }
        last_mouse = curr_mouse;

        if is_key_pressed(KeyCode::R) {
            fluid.reset()?;
        }

        fluid.step(DT * frame_scale, DT)?;

        clear_background(BLACK);

        {
            let pixels = image.get_image_data_mut();
            for j in 1..=GRID_HEIGHT {
                for i in 1..=GRID_WIDTH {
                    let d = fluid.dens_host[ix(i, j, GRID_WIDTH)];
                    let k = ix(i, j, GRID_WIDTH);
                    let d = if fluid.solid_host[k] != 0 {
                        let stride = GRID_WIDTH + 2;
                        let (mut sum, mut cnt) = (0.0, 0.0);
                        for m in [k - 1, k + 1, k - stride, k + stride] {
                            if fluid.solid_host[m] == 0 {
                                sum += fluid.dens_host[m];
                                cnt += 1.0;
                            }
                        }
                        if cnt > 0.0 { sum / cnt } else { 0.0 }
                    } else {
                        d
                    };
                    pixels[(j - 1) * GRID_WIDTH + (i - 1)] = density_to_color(d).into();
                }
            }
        }
        texture.update(&image);
        draw_texture_ex(
            &texture, ox, oy, WHITE,
            DrawTextureParams {
                dest_size: Some(vec2(side, side)),
                ..Default::default()
            },
        );

        let c = fluid.obstacle;
        draw_poly(
            ox + (c.x - 0.5) * cell,
            oy + (c.y - 0.5) * cell,
            128,
            (c.r + 0.5) * cell,
            0.0,
            DARKGRAY,
        );
        draw_rectangle_lines(ox, oy, side, side, 2.0, WHITE);
        draw_text(&format!("FPS: {}", get_fps()), 10.0, 20.0, 30.0, GREEN);
        next_frame().await
    }
}