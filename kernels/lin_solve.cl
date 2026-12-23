#define IX(i, j, N) ((i) + (j) * (N + 2))
#define SOL(i, j) (solid[IX(i, j, N)])

/*
Handle mouse input
Inject fluid
*/
__kernel void inject_fluid_kernel(
const int N,
const int mouse_x,
const int mouse_y,
const float brush_radius,
const float density_amt,
const float force_x,
const float force_y,
__global float* dens,
__global float* u,
__global float* v,
__global const int* solid)
{
int idx = get_global_id(0);
int i = (idx % N) + 1;
int j = (idx / N) + 1;
if (SOL(i, j)) return;

float dx = (float)i - (float)mouse_x;
float dy = (float)j - (float)mouse_y;
float dist_sq = dx * dx + dy * dy;
float r_sq = brush_radius * brush_radius;

if (dist_sq <= r_sq) {
    float strength = 1.0f - (sqrt(dist_sq) / (brush_radius + 0.0001f));
    dens[IX(i, j, N)] += strength * density_amt;
    if (fabs(force_x) + fabs(force_y) > 0.0f) {
        u[IX(i, j, N)] += (force_x - u[IX(i, j, N)]) * strength;
        v[IX(i, j, N)] += (force_y - v[IX(i, j, N)]) * strength;
    }
}


}

/*
Gauss-Seidel iterative solver.
Solves system of linear equations
*/
__kernel void lin_solve_iter(
const int N,
__global float* x,
__global const float* x0,
const float a,
const float c,
const int B,
const int color,
__global const int* solid)
{
int idx = get_global_id(0);
int half_n = N / 2;
int j = idx / half_n + 1;
if (j > N) return;
int k = idx % half_n;
int i = 2 * k + 1 + ((((1 + j) & 1) != color) ? 1 : 0);

if (SOL(i, j)) { x[IX(i, j, N)] = 0.0f; return; }
float sx = (B == 1) ? -1.0f : 1.0f;
float sy = (B == 2) ? -1.0f : 1.0f;
float c0 = x[IX(i, j, N)];
float l = (i == 1 || SOL(i - 1, j)) ? sx * c0 : x[IX(i - 1, j, N)];
float r = (i == N || SOL(i + 1, j)) ? sx * c0 : x[IX(i + 1, j, N)];
float d = (j == 1 || SOL(i, j - 1)) ? sy * c0 : x[IX(i, j - 1, N)];
float u = (j == N || SOL(i, j + 1)) ? sy * c0 : x[IX(i, j + 1, N)];

x[IX(i, j, N)] = (x0[IX(i, j, N)] + a * (l + r + d + u)) / c;
}

__kernel void obstacle_dye_kernel(
const int N,
const float cx,
const float cy,
const float r,
const float band,
const float dye,
__global float* dens,
__global const int* solid)
{
int idx = get_global_id(0);
int i = (idx % N) + 1;
int j = (idx / N) + 1;
if (SOL(i, j)) return;

float dx = (float)i - cx;
float dy = (float)j - cy;
float dist = sqrt(dx * dx + dy * dy);
if (dist > r + band) return;

float w = clamp(1.0f - (dist - r) / band, 0.0f, 1.0f);
dens[IX(i, j, N)] += dye * w;
}

/*
Advection step.
Enforces that fluids at any location in
the grid maintain fluid properties 
like density or velocity across the flow field.
*/
__kernel void advect_kernel(
const int N,
const float dt,
__global float* d,
__global const float* d0,
__global const float* u,
__global const float* v,
__global const int* solid)
{
int idx = get_global_id(0);
int i = (idx % N) + 1;
int j = (idx / N) + 1;
if (SOL(i, j)) { d[IX(i, j, N)] = 0.0f; return; }

float dt0 = dt * (float)N;
float tx = dt0 * u[IX(i, j, N)];
float ty = dt0 * v[IX(i, j, N)];

float x = (float)i;
float y = (float)j;
for (int s = 1; s <= 8; s++) {
    float fx = (float)i - tx * (float)s / 8.0f;
    float fy = (float)j - ty * (float)s / 8.0f;
    int ci = clamp((int)(fx + 0.5f), 0, N + 1);
    int cj = clamp((int)(fy + 0.5f), 0, N + 1);
    if (SOL(ci, cj)) break;
    x = fx;
    y = fy;
}

if (x < 0.5f) x = 0.5f;
if (x > (float)N + 0.5f) x = (float)N + 0.5f;
int i0 = (int)x;
int i1 = i0 + 1;

if (y < 0.5f) y = 0.5f;
if (y > (float)N + 0.5f) y = (float)N + 0.5f;
int j0 = (int)y;
int j1 = j0 + 1;

float s1 = x - (float)i0;
float s0 = 1.0f - s1;
float t1 = y - (float)j0;
float t0 = 1.0f - t1;

float w00 = SOL(i0, j0) ? 0.0f : s0 * t0;
float w01 = SOL(i0, j1) ? 0.0f : s0 * t1;
float w10 = SOL(i1, j0) ? 0.0f : s1 * t0;
float w11 = SOL(i1, j1) ? 0.0f : s1 * t1;
float tot = w00 + w01 + w10 + w11;
d[IX(i, j, N)] = (tot < 1e-6f) ? 0.0f :
    (w00 * d0[IX(i0, j0, N)] + w01 * d0[IX(i0, j1, N)] +
     w10 * d0[IX(i1, j0, N)] + w11 * d0[IX(i1, j1, N)]) / tot;


}

/*
Projection. enforce grad u = 0.
Calculate divergence.
*/
__kernel void project_step1(
const int N,
__global const float* u,
__global const float* v,
__global float* p,
__global float* div,
__global const int* solid,
const float ous,
const float ovs)
{
int idx = get_global_id(0);
int i = (idx % N) + 1;
int j = (idx / N) + 1;

if (SOL(i, j)) { div[IX(i, j, N)] = 0.0f; p[IX(i, j, N)] = 0.0f; return; }

float uc = u[IX(i, j, N)];
float vc = v[IX(i, j, N)];
float ur = SOL(i + 1, j) ? 2.0f * ous - uc : u[IX(i + 1, j, N)];
float ul = SOL(i - 1, j) ? 2.0f * ous - uc : u[IX(i - 1, j, N)];
float vu = SOL(i, j + 1) ? 2.0f * ovs - vc : v[IX(i, j + 1, N)];
float vd = SOL(i, j - 1) ? 2.0f * ovs - vc : v[IX(i, j - 1, N)];

float h = 1.0f / (float)N;
div[IX(i, j, N)] = -0.5f * h * (ur - ul + vu - vd);
p[IX(i, j, N)] = 0.0f;


}

/*
Projection. enforce grad u = 0.
Subtract pressure gradient from vels.
*/
__kernel void project_step2(
const int N,
__global float* u,
__global float* v,
__global const float* p,
__global const int* solid)
{
int idx = get_global_id(0);
int i = (idx % N) + 1;
int j = (idx / N) + 1;

if (SOL(i, j)) { u[IX(i, j, N)] = 0.0f; v[IX(i, j, N)] = 0.0f; return; }

float pc = p[IX(i, j, N)];
float pr = SOL(i + 1, j) ? pc : p[IX(i + 1, j, N)];
float pl = SOL(i - 1, j) ? pc : p[IX(i - 1, j, N)];
float pu = SOL(i, j + 1) ? pc : p[IX(i, j + 1, N)];
float pd = SOL(i, j - 1) ? pc : p[IX(i, j - 1, N)];

float h = 1.0f / (float)N;
u[IX(i, j, N)] -= 0.5f * (pr - pl) / h;
v[IX(i, j, N)] -= 0.5f * (pu - pd) / h;


}

/*
Make sure fluid stays inside the sim window
*/
__kernel void set_bounds_kernel(
const int N,
const int B,
__global float* x)
{
int idx = get_global_id(0);
int i = idx + 1;

if (i <= N) {
    x[IX(0, i, N)]     = (B == 1) ? -x[IX(1, i, N)] : x[IX(1, i, N)];
    x[IX(N + 1, i, N)] = (B == 1) ? -x[IX(N, i, N)] : x[IX(N, i, N)];
    x[IX(i, 0, N)]     = (B == 2) ? -x[IX(i, 1, N)] : x[IX(i, 1, N)];
    x[IX(i, N + 1, N)] = (B == 2) ? -x[IX(i, N, N)] : x[IX(i, N, N)];
}

if (idx == 0) {
    float sx = (B == 1) ? -1.0f : 1.0f;
    float sy = (B == 2) ? -1.0f : 1.0f;
    float k = 0.5f * (sx + sy);
    x[IX(0, 0, N)]         = k * x[IX(1, 1, N)];
    x[IX(0, N + 1, N)]     = k * x[IX(1, N, N)];
    x[IX(N + 1, 0, N)]     = k * x[IX(N, 1, N)];
    x[IX(N + 1, N + 1, N)] = k * x[IX(N, N, N)];
}


}

/*
Decay density
*/
__kernel void decay_kernel(const int size, __global float* dens, float decay) {
int idx = get_global_id(0);
if (idx < size) dens[idx] *= decay;
}