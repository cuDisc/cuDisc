#include <cmath>

#include <cublas_v2.h>

#include "field.h"
#include "grid.h"
#include "matrix_utils.h"
#include "reductions.h"
#include "utils.h"

namespace Reduction {

double sum_abs(const CudaArray<double>& x, int n) {
    double result = 0 ;
    if (cublasDasum(CublasHandle::get(), n, x.get(), 1, &result) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("Reduction::sum_abs: cublasDasum failed") ;
    check_CUDA_errors("Reduction::sum_abs") ;
    return result ;
}

double norm2(const CudaArray<double>& x, int n) {
    double result = 0 ;
    if (cublasDnrm2(CublasHandle::get(), n, x.get(), 1, &result) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("Reduction::norm2: cublasDnrm2 failed") ;
    check_CUDA_errors("Reduction::norm2") ;
    return result ;
}

// Each group of 32 threads (threadIdx.x) sums the species of one cell, so
// blockDim must be (32, sum_species_cells). The tree sum uses shared memory
// rather than warp shuffles so that it does not depend on the warp size.
const int sum_species_cells = 8 ;

// Sums the nseg segments of seglen entries of each cell:
//   out(i,j,s) = sum_{k<seglen} in(i,j,s*seglen + k)
// Each (cell, segment) pair is one "row" handled by 32 threads.
__global__ void _sum_species(GridRef g, Field3DConstRef<double> in, int nseg, int seglen, Field3DRef<double> out) {

    __shared__ double buf[sum_species_cells][32] ;

    int NZ = g.Nphi + 2*g.Nghost ;
    int nrow = (g.NR + 2*g.Nghost) * NZ * nseg ;

    // The loop bounds are the same for every thread in the block, as all of
    // them must reach the __syncthreads.
    for (int r0=blockIdx.x*blockDim.y; r0<nrow; r0+=blockDim.y*gridDim.x) {
        int r = r0 + threadIdx.y ;
        int c = r / nseg, s = r % nseg ;
        int i = c / NZ, j = c % NZ ;

        double sum = 0 ;
        if (r < nrow)
            for (int k=threadIdx.x; k<seglen; k+=blockDim.x)
                sum += in(i,j,s*seglen + k) ;
        buf[threadIdx.y][threadIdx.x] = sum ;
        __syncthreads() ;

        for (int n=16; n>0; n/=2) {
            if (threadIdx.x < n)
                buf[threadIdx.y][threadIdx.x] += buf[threadIdx.y][threadIdx.x + n] ;
            __syncthreads() ;
        }
        if (r < nrow && threadIdx.x == 0)
            out(i,j,s) = buf[threadIdx.y][0] ;
        __syncthreads() ;
    }
}

static void _launch_sum_species(const Grid& g, Field3DConstRef<double> in, int nseg, int seglen, Field3DRef<double> out) {

    int nrow = (g.NR + 2*g.Nghost) * (g.Nphi + 2*g.Nghost) * nseg ;
    dim3 threads(32, sum_species_cells) ;
    int blocks = (nrow + sum_species_cells - 1) / sum_species_cells ;

    _sum_species<<<blocks, threads>>>(g, in, nseg, seglen, out) ;
    check_CUDA_errors("Reduction::sum_species") ;
}

void sum_species(const Grid& g, const Field3D<double>& in, Field<double>& out) {
    _launch_sum_species(g, in, 1, in.Nd, Field3DRef<double>(out)) ;
}

void sum_species(const Grid& g, const Field4D<double>& in, Field3D<double>& out) {
    if (out.Nd != in.Ns)
        throw std::invalid_argument("Reduction::sum_species: out must have one entry per species") ;
    _launch_sum_species(g, in.flat(), in.Ns, in.Nd, out) ;
}

} // namespace Reduction
