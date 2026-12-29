/* MakoXC C interface. Mirrors Fig. 1 of arXiv:2609.01025:
 *
 *   DFT software | before SCF : makoxc_create      -> Matrix-Aligned Cells   (III-A)
 *                |              makoxc_before_scf  -> Sparsity-Guided Activation (III-B)
 *                | SCF loop   : makoxc_build_xc    -> Kernel-Fused Pipeline  (III-C)
 *
 * Every function returning int gives 0 on success; makoxc_last_error() has the text. */
#ifndef MAKOXC_H
#define MAKOXC_H
#ifdef __cplusplus
extern "C" {
#endif
typedef struct makoxc_engine makoxc_engine;

/* What the host DFT program hands over. All pointers are host memory, copied. */
typedef struct {
  int nshell;                /* contracted shells, spherical, l <= 4 */
  const double *center;      /* [nshell][3] bohr */
  const int *l, *nprim;      /* [nshell] */
  const int *prim_offset;    /* [nshell] into exps / coeffs */
  const int *ao_offset;      /* [nshell] first AO of the shell in the host's ordering */
  int nprim_total;
  const double *exps, *coeffs; /* radial part: sum c exp(-a r^2); angular part as in PySCF */
  int nao;
  long ngrid;
  const double *coords;      /* [ngrid][3] bohr */
  const double *weights;     /* [ngrid] */
} makoxc_system;

typedef struct {
  double eps_ao;             /* value-based filtering, default 1e-10 */
  double eps_pair;           /* correspondence activation, default 1e-10 */
  double eps_gate;           /* normcache gating, default 1e-10 */
  double buffer_gb;          /* device memory for Grid-AO MACs, default 8 */
  int sort_by_norm;          /* order AOs inside a cell row by magnitude, default 1 */
  int nspin;                 /* 1 or 2 */
  int device;                /* CUDA device id */
  int rho_width, vxc_width;  /* MAC columns per kernel block, 1 or 2; 0: measured once and chosen.
                                Potential of a GGA: 1 one cell row, 2 two rows, 3 two rows and two columns */
  int rank, nranks;          /* static split of the grid over GPUs; sum the results */
  int keep_all_points;       /* 1: keep points of zero weight, which non-local functionals need; default 0 */
} makoxc_options;

typedef struct {
  long n_cell_rows, n_macs, n_dense_macs, n_batches, n_grid_used;
  long n_pair_tiles, n_pair_tiles_total;
  double nao_per_row, gemm_flops;       /* per rho + vxc evaluation, before gating */
  double t_mac, t_sga;                  /* seconds */
  double t_ao, t_rho, t_func, t_vxc;    /* last build, only when profiling is on */
  int ao_cached, rho_width, vxc_width;
} makoxc_stats;

/* Functional callback for anything not built in. Device pointers.
 * rho [nspin][nvar][np] (rho, dx, dy, dz, tau); exc [np] per particle;
 * v   [nspin][nvar][np] = d(rho*exc)/d(rho variable), as PySCF eval_xc_eff. */
typedef int (*makoxc_functional_cb)(void *user, int nspin, int nvar, long np,
                                    const double *rho, double *exc, double *v);

void makoxc_default_options(makoxc_options *);
makoxc_engine *makoxc_create(const makoxc_system *, const makoxc_options *);
/* name: lda | svwn | blyp | b3lyp | pbe | pbe0 ... semilocal part only, closed shell */
int makoxc_set_functional(makoxc_engine *, const char *name);
/* family: 0 LDA, 1 GGA, 2 meta-GGA (tau only) */
int makoxc_set_functional_callback(makoxc_engine *, int family, makoxc_functional_cb, void *user);
/* Functional that couples grid points, such as a neural network. Called once per build with the
 * whole grid in the host's order (coords / weights of makoxc_create). Device pointers.
 * rho [nspin][nvar][ngrid] as above; *exc: total energy; v [nspin][nvar][ngrid] = dE/d(rho variable),
 * so v already contains the quadrature weights. rho and v stay at the same address between builds.
 * Needs keep_all_points = 1 and nranks = 1. */
typedef int (*makoxc_grid_functional_cb)(void *user, int nspin, int nvar, long ngrid,
                                         const double *rho, double *exc, double *v);
int makoxc_set_grid_functional_callback(makoxc_engine *, int family, makoxc_grid_functional_cb, void *user);
/* Host shell pairs surviving its own screening ([npair][2]); NULL: MakoXC builds a rigorous list. */
int makoxc_before_scf(makoxc_engine *, long npair, const int *shell_pairs);
/* D, V: [nspin][nao][nao], host or device pointers (detected). V is overwritten.
 * nelec: [nspin], integrated electron number per spin channel. */
int makoxc_build_xc(makoxc_engine *, const double *D, double *exc, double *nelec, double *V);
int makoxc_get_stats(const makoxc_engine *, makoxc_stats *);
void makoxc_set_profiling(makoxc_engine *, int on);
void makoxc_destroy(makoxc_engine *);
const char *makoxc_last_error(void);
#ifdef __cplusplus
}
#endif
#endif
