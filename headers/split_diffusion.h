#ifndef _CUDISC_SPLIT_DIFFUSION_H_
#define _CUDISC_SPLIT_DIFFUSION_H_

#include "cuda_array.h"
#include "dustdynamics.h"
#include "field.h"
#include "grid.h"

/* class SplitDiffusion
 *
 *   Dust diffusion split off from the transport and integrated with the RKL2
 *   super-time-stepping method (Meyer et al. 2012, see super_stepping.h). Use
 *   it with DustDynamics::disable_diffusion(), calling it after the advection
 *   step:
 *
 *       dyn(g, Ws_d, Ws_g, dt) ;
 *       diffusion(g, Ws_d, Ws_g, D, cs, dt) ;
 *
 *   The time-step is then limited only by advection, however fine the grid
 *   (e.g. ThetaSpacing::sinh near the mid-plane): the number of RKL2 stages
 *   grows as sqrt(dt / dt_explicit).
 *
 *   Boundaries: all closed. There is no diffusive flux through R_in, R_out,
 *   the mid-plane or the top of the grid; advection keeps the boundaries set
 *   in DustDynamics.
 *
 *   Method:
 *   - The fluxes are those of the diffusion in DustDynamics (down the gradient
 *     of the mixing ratio c = rho_d / rho_g on the non-orthogonal mesh, only the
 *     normal term next to gas-floor cells, none between floor cells, and the
 *     flux limiter |F| <~ 0.5 (rho_l + rho_r) c_s), so that switching to the
 *     split diffusion changes the time integration, not the physics. They are
 *     written as sums of differences of c, so a uniform mixing ratio has no
 *     flux whatever the round-off and dust at the floor stays exactly there;
 *     each face flux enters both of its cells, so mass is conserved.
 *   - D is that of compute_D (rho_g nu / Sc, the same for every size; bin 0
 *     is used). The face coefficients are rebuilt on every call, as the gas
 *     evolves.
 *   - The explicit (forward-Euler) limit is from Gershgorin's theorem on the
 *     same coefficients (the limiter only reduces the fluxes).
 *   - Each super-step is limited to max_dt_ratio * dt_explicit, with longer
 *     steps sub-cycled. The non-orthogonal stencil has complex eigenvalues
 *     where the gas density changes rapidly (e.g. at large heights on a power
 *     grid), and RKL2 with too many stages is unstable there.
 *   - Momentum: as in DustDynamics, a diffusive mass flux carries the velocity
 *     of the cell it leaves. The fluxes integrated over the step are carried
 *     through the (linear) RKL2 recursion; the new velocity of a cell is the
 *     mass-weighted mean of the dust that stays and the dust that enters, so
 *     it is bounded by the old velocities however long the step.
 *   - RKL2 does not preserve positivity: negative densities are reset to
 *     floor * rho_g, and the mass this adds is recorded (added_mass).
 */
class SplitDiffusion {
  public:
    // floor and gas_floor as passed to DustDynamics
    SplitDiffusion(const Grid& g, int n_spec, double floor, double gas_floor, double max_dt_ratio=100) ;

    /* Diffuse the dust densities over dt.
     *  Returns: the total number of RKL2 stages used.
     */
    int operator()(const Grid& g, Field3D<Prims>& w_dust, const Field<Prims>& w_gas,
                   const Field3D<double>& D, const Field<double>& cs, double dt) ;

    // Explicit limit for the gas and D of the last call
    double get_explicit_limit() const { return _dt_explicit ; }

    // Mass added by the positivity floor so far (in units of sum rho * volume)
    double added_mass() const ;
    void set_added_mass(double m) ;

    // Lower-level access, for testing
    void update_coefficients(const Grid& g, const Field<Prims>& w_gas, const Field3D<double>& D) ;
    void rate(const Grid& g, const Field<Prims>& w_gas, const Field<double>& cs,
              const Field3D<double>& rho, Field3D<double>& drho_dt) const ;

  private:
    Field3D<double> _CR, _CZ, _U ;   // face coefficients (R, Z faces), RKL2 state (densities, integrated fluxes)
    Field3D<Prims> _v_new ;          // velocities after diffusion
    Field<double> _dt_FE ;
    CudaArray<double> _added ;
    double _floor, _gas_floor, _max_dt_ratio, _dt_explicit ;
} ;

#endif//_CUDISC_SPLIT_DIFFUSION_H_
