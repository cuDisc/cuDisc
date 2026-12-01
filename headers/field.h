#ifndef _CUDISC_FIELD_H_
#define _CUDISC_FIELD_H_

#include "cuda_array.h"

template <typename T> class FieldRef ;
template <typename T> class FieldConstRef ;

template <typename T> class Field3DRef ;
template <typename T> class Field3DConstRef ;


/* class Field
 *
 *  Simple data class for holding 2D array data.
 * 
 *  The data is stored in C-order (i.e. the the Z-index runs fastest), with
 *  each row padded to be a multiple of block_size. Thefere, to access the 
 *  i-th element in R and j-th element in Z, use 
 *      field[i*stride + j].
 *
 *  A helper function index(i, j) provides this for convenience.
 */
template<typename T>
class Field {

 public:
   int stride ;

   Field(int NR, int NZ, int block_size=-1)
    {   
        if (block_size < 0) { // Use a power of 2, up to 128 bytes
            block_size = 1 ; 
            int max_size = 128/sizeof(T) ;
            while (block_size < NZ && block_size < max_size)
                block_size *= 2 ;
        }
        // Setup storage, padding the storage in phi to be a multiple of block_size:
        stride = block_size * ((NZ + block_size-1) / block_size) ;

        _ptr = make_CudaArray<T>(NR * stride) ;
    }

    int index(int i, int j) const {
        return i*stride + j ;
    }

    T& operator[](int l) {
        return _ptr[l] ;
    }

    T operator[](int l) const {
        return _ptr[l] ;
    }

    T& operator()(int i, int j) {
        return _ptr[index(i,j)] ;
    }

    T operator()(int i, int j) const {
        return _ptr[index(i,j)] ;
    }

    CudaArray<T>& get() {
        return _ptr ;
    }

    const CudaArray<T>& get() const {
        return _ptr ;
    }

 private:
    CudaArray<T> _ptr; 

    friend class FieldRef<T> ;
    friend class FieldConstRef<T> ;

    friend class Field3DRef<T> ;
    friend class Field3DConstRef<T> ;
} ;

/* class FieldRef
 *
 * Reference type for Field class template.
 *  
 * This class exists to enable copying Field objects to the GPU. Since objects
 * can't be passed by reference to __global__ functions we need a special class
 * to handle this. Note that passing by value is impossible because CudaArrays
 * are non-copyable.
 */
template<typename T>
class FieldRef {

 public:
    int stride ;

    FieldRef(Field<T>& f)
      : stride(f.stride), _ptr(f._ptr.get())
    {  } ;

    __host__ __device__ 
    int index(int i, int j) const {
        return i*stride + j ;
    }

    __host__ __device__ 
    T& operator[](int l) {
        return _ptr[l] ;
    }

    __host__ __device__ 
    T operator[](int l) const {
        return _ptr[l] ;
    }


    __host__ __device__ 
    T& operator()(int i, int j) {
        return _ptr[index(i,j)] ;
    }

    __host__ __device__ 
    T operator()(int i, int j) const {
        return _ptr[index(i,j)] ;
    }


    __host__ __device__ 
    T* get() {
        return _ptr ;
    }
    
    __host__ __device__ 
    const T* get() const {
        return _ptr ;
    }

 private:
    T* _ptr; 

    friend class FieldConstRef<T> ;
} ;

/* class FieldConstRef
 *
 * Const Reference type for Field class template.
 *  
 * This class exists to enable copying const Field objects to the GPU. Since 
 * objects can't be passed by reference to __global__ functions we need a
 * special class to handle this. Note that passing by value is impossible 
 * because CudaArrays are non-copyable.
 */
template<typename T>
class FieldConstRef {

 public:
    int stride ;

    FieldConstRef(const Field<T>& f)
      : stride(f.stride), _ptr(f._ptr.get())
    {  } ;

    
    FieldConstRef(const FieldRef<T>& f)
      : stride(f.stride), _ptr(f._ptr)
    {  } ;


    __host__ __device__ 
    int index(int i, int j) const {
        return i*stride + j ;
    }

    __host__ __device__ 
    T operator[](int l) const {
        return _ptr[l] ;
    }

    __host__ __device__ 
    T operator()(int i, int j) const {
        return _ptr[index(i,j)] ;
    }

    __host__ __device__ 
    const T* get() const {
        return _ptr ;
    }

 private:
    const T* _ptr; 

} ;


/* class Field3D
 *
 *  Simple data class for holding 3D array data.
 * 
 *  The data is stored in C-order (i.e. the last index runs fastest), with
 *  each row padded to be a multiple of block_size. Thefere, to access the 
 *  i-th element in R and j-th element in Z, use 
 *      field[i*stride_Zd + j*stride_d  + k].
 *
 *  A helper function index(i, j, k) provides this for convenience.
 */
template<typename T>
class Field3D {

 public:
   int Nd ;
   int stride_Zd ;
   int stride_d ;



   Field3D(int NR, int NZ, int Nd_, int block_size=-1)
    {   
        // Setup storage, padding the storage in phi to be a multiple of block_size:
        Nd = Nd_;
        if (block_size < 0) { // Use a power of 2, up to 128 bytes
            block_size = 1 ; 
            int max_size = 128/sizeof(T) ;
            while (block_size < Nd && block_size < max_size)
                block_size *= 2 ;
        }
        stride_d = block_size * ((Nd + block_size-1) / block_size) ;
        stride_Zd = NZ * stride_d ;

       _ptr = make_CudaArray<T>(NR * stride_Zd) ;
    }

    int index(int i, int j, int k) const {
        return i*stride_Zd + j*stride_d  + k ;
    }

    T& operator[](int l) {
        return _ptr[l] ;
    }

    T operator[](int l) const {
        return _ptr[l] ;
    }

    T& operator()(int i, int j, int k) {
        return _ptr[index(i,j,k)] ;
    }

    T operator()(int i, int j, int k) const {
        return _ptr[index(i,j,k)] ;
    }


    CudaArray<T>& get() {
        return _ptr ;
    }

    const CudaArray<T>& get() const {
        return _ptr ;
    }

 private:
    CudaArray<T> _ptr; 

    friend class Field3DRef<T> ;
    friend class Field3DConstRef<T> ;
} ;


/* class Field3DRef
 *
 * Reference type for Field3D class template.
 *  
 * This class exists to enable copying Field3D objects to the GPU. Since objects
 * can't be passed by reference to __global__ functions we need a special class
 * to handle this. Note that passing by value is impossible because CudaArrays
 * are non-copyable.
 */
template<typename T>
class Field3DRef {

 public:
   int Nd ;
   int stride_Zd ;
   int stride_d ;

    Field3DRef(Field3D<T>& f)
      : Nd(f.Nd), stride_Zd(f.stride_Zd), stride_d(f.stride_d),
       _ptr(f._ptr.get())
    {  } ;

    explicit Field3DRef(Field<T>& f)
      : Nd(1), stride_Zd(f.stride), stride_d(1),
        _ptr(f._ptr.get())
    { } ;

    // View of the entries [k0, k0+n) of each cell of f. stride_d is still
    // that of f, so the view must only be accessed through (i,j,k).
    __host__ __device__
    Field3DRef(const Field3DRef<T>& f, int k0, int n)
      : Nd(n), stride_Zd(f.stride_Zd), stride_d(f.stride_d),
        _ptr(f._ptr + k0)
    { } ;

    __host__ __device__ 
    int index(int i, int j, int k) const {
        return i*stride_Zd + j*stride_d  + k ;
    }

    __host__ __device__ 
    T& operator[](int l) {
        return _ptr[l] ;
    }

    __host__ __device__ 
    T operator[](int l) const {
        return _ptr[l] ;
    }

    __host__ __device__ 
    T& operator()(int i, int j, int k) {
        return _ptr[index(i,j,k)] ;
    }

    __host__ __device__ 
    T operator()(int i, int j, int k) const {
        return _ptr[index(i,j,k)] ;
    }

    __host__ __device__ 
    T* get() {
        return _ptr ;
    }
    
    __host__ __device__ 
    const T* get() const {
        return _ptr ;
    }

 private:
    T* _ptr; 

    friend class Field3DConstRef<T> ;
} ;

/* class Field3DConstRef
 *
 * Const Reference type for Field3D class template.
 *  
 * This class exists to enable copying const Field3D objects to the GPU. Since 
 * objects can't be passed by reference to __global__ functions we need a
 * special class to handle this. Note that passing by value is impossible 
 * because CudaArrays are non-copyable.
 */
template<typename T>
class Field3DConstRef {

 public:
   int Nd ;
   int stride_Zd ;
   int stride_d ;

    Field3DConstRef(const Field3D<T>& f)
      : Nd(f.Nd), stride_Zd(f.stride_Zd), stride_d(f.stride_d),
       _ptr(f._ptr.get())  
    {  } ;

    __host__ __device__
    Field3DConstRef(const Field3DRef<T>& f)
      : Nd(f.Nd), stride_Zd(f.stride_Zd), stride_d(f.stride_d),
       _ptr(f._ptr)  
    {  } ;

    explicit Field3DConstRef(const Field<T>& f)
      : Nd(1), stride_Zd(f.stride), stride_d(1),
        _ptr(f._ptr.get())
    { } ;

    // View of the entries [k0, k0+n) of each cell of f (see Field3DRef)
    __host__ __device__
    Field3DConstRef(const Field3DConstRef<T>& f, int k0, int n)
      : Nd(n), stride_Zd(f.stride_Zd), stride_d(f.stride_d),
        _ptr(f._ptr + k0)
    { } ;

    __host__ __device__ 
    int index(int i, int j, int k) const {
        return i*stride_Zd + j*stride_d  + k ;
    }

    __host__ __device__ 
    T operator[](int l) const {
        return _ptr[l] ;
    }
    
    __host__ __device__ 
    T operator()(int i, int j, int k) const {
        return _ptr[index(i,j,k)] ;
    }

    __host__ __device__ 
    const T* get() const {
        return _ptr ;
    }

 private:
    const T* _ptr;

} ;


/* class Field4D
 *
 *  A Field3D with an extra (species) index: element (i, j, s, k) for s < Ns
 *  and k < Nd. The species of a cell are stored one after another with no
 *  padding between them, i.e. as entry s*Nd + k of a Field3D with Ns*Nd
 *  entries per cell. Hence there are two 3D views of the same memory:
 *    - flat(): the whole Field3D, e.g. for code that treats the species as
 *      extra bins (coagulation tracers, DensityView, floors, I/O);
 *    - species(s): a Field3DRef to the Nd entries of species s, which 3D
 *      kernels can use unchanged. It shares the stride of the whole cell, so
 *      it must only be accessed through (i,j,k), never as a flat buffer.
 */
template<typename T> class Field4DRef ;
template<typename T> class Field4DConstRef ;

template<typename T>
class Field4D {

 public:
    int Ns ;
    int Nd ;

    Field4D(int NR, int NZ, int Ns_, int Nd_, int block_size=-1)
      : Ns(Ns_), Nd(Nd_), _f(NR, NZ, Ns_*Nd_, block_size)
    { }

    T& operator()(int i, int j, int s, int k) {
        return _f(i, j, s*Nd + k) ;
    }

    T operator()(int i, int j, int s, int k) const {
        return _f(i, j, s*Nd + k) ;
    }

    Field3D<T>& flat() { return _f ; }
    const Field3D<T>& flat() const { return _f ; }

    Field3DRef<T> species(int s) {
        return Field3DRef<T>(Field3DRef<T>(_f), s*Nd, Nd) ;
    }

    Field3DConstRef<T> species(int s) const {
        return Field3DConstRef<T>(Field3DConstRef<T>(_f), s*Nd, Nd) ;
    }

 private:
    Field3D<T> _f ;
} ;

/* class Field4DRef / Field4DConstRef
 *
 * Reference types for Field4D, for passing to kernels (see Field3DRef).
 */
template<typename T>
class Field4DRef {

 public:
    int Ns ;
    int Nd ;

    Field4DRef(Field4D<T>& f)
      : Ns(f.Ns), Nd(f.Nd), _f(f.flat())
    { }

    __host__ __device__
    T& operator()(int i, int j, int s, int k) {
        return _f(i, j, s*Nd + k) ;
    }

    __host__ __device__
    T operator()(int i, int j, int s, int k) const {
        return _f(i, j, s*Nd + k) ;
    }

    __host__ __device__
    Field3DRef<T> flat() const { return _f ; }

    __host__ __device__
    Field3DRef<T> species(int s) const {
        return Field3DRef<T>(_f, s*Nd, Nd) ;
    }

 private:
    Field3DRef<T> _f ;

    friend class Field4DConstRef<T> ;
} ;

template<typename T>
class Field4DConstRef {

 public:
    int Ns ;
    int Nd ;

    Field4DConstRef(const Field4D<T>& f)
      : Ns(f.Ns), Nd(f.Nd), _f(f.flat())
    { }

    __host__ __device__
    Field4DConstRef(const Field4DRef<T>& f)
      : Ns(f.Ns), Nd(f.Nd), _f(f._f)
    { }

    __host__ __device__
    T operator()(int i, int j, int s, int k) const {
        return _f(i, j, s*Nd + k) ;
    }

    __host__ __device__
    Field3DConstRef<T> flat() const { return _f ; }

    __host__ __device__
    Field3DConstRef<T> species(int s) const {
        return Field3DConstRef<T>(_f, s*Nd, Nd) ;
    }

 private:
    Field3DConstRef<T> _f ;
} ;


#endif