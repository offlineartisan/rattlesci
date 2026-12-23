//! Applies a 1-D kernel along one axis of strided N-D arrays, as NumPy lays them out.

use std::mem::size_of;

/// A NumPy array's buffer: data pointer, shape and byte strides.
#[derive(Clone, Copy)]
pub struct Strided<'a, T> {
    pub ptr: *mut T,
    pub shape: &'a [isize],
    pub strides: &'a [isize],
}

impl<'a, T> Strided<'a, T> {
    /// `shape` and `strides` must each point at `ndim` values.
    pub unsafe fn new(
        ptr: *mut T,
        ndim: usize,
        shape: *const isize,
        strides: *const isize,
    ) -> Self {
        unsafe {
            Self {
                ptr,
                shape: crate::abi::slice(shape, ndim),
                strides: crate::abi::slice(strides, ndim),
            }
        }
    }

    /// Byte range `[lo, hi)` the array touches, relative to nothing (absolute addresses).
    fn extent(&self) -> (isize, isize) {
        let (mut lo, mut hi) = (
            self.ptr as isize,
            self.ptr as isize + size_of::<T>() as isize,
        );
        for (&n, &s) in self.shape.iter().zip(self.strides) {
            let span = (n - 1).max(0) * s;
            if span < 0 { lo += span } else { hi += span }
        }
        (lo, hi)
    }
}

/// Calls `f(input_line, output_line)` for every line along `axis`.
///
/// The arrays must agree on every axis except `axis`, where the lengths may differ. Lines that are
/// contiguous in memory are passed without copying, unless the two arrays overlap; in-place use is
/// therefore safe. `output_line` arrives with unspecified contents and must be fully written.
///
/// # Safety
/// Both views must describe live, aligned buffers.
pub unsafe fn map_lines<A: Copy + Default, B: Copy + Default>(
    input: Strided<A>,
    output: Strided<B>,
    axis: usize,
    mut f: impl FnMut(&[A], &mut [B]),
) {
    let ndim = input.shape.len();
    assert_eq!(ndim, output.shape.len());
    assert!(axis < ndim);
    for d in 0..ndim {
        assert!(d == axis || input.shape[d] == output.shape[d]);
        if d != axis && input.shape[d] == 0 {
            return;
        }
    }
    let (n_in, n_out) = (input.shape[axis] as usize, output.shape[axis] as usize);
    let (s_in, s_out) = (input.strides[axis], output.strides[axis]);
    let ((ilo, ihi), (olo, ohi)) = (input.extent(), output.extent());
    let disjoint = ihi <= olo || ohi <= ilo;
    let direct_in = disjoint && (n_in <= 1 || s_in == size_of::<A>() as isize);
    let direct_out = disjoint && (n_out <= 1 || s_out == size_of::<B>() as isize);
    let mut buf_in = vec![A::default(); if direct_in { 0 } else { n_in }];
    let mut buf_out = vec![B::default(); if direct_out { 0 } else { n_out }];

    let mut idx = vec![0isize; ndim];
    let (mut off_in, mut off_out) = (0isize, 0isize);
    loop {
        unsafe {
            let p_in = input.ptr.byte_offset(off_in);
            let p_out = output.ptr.byte_offset(off_out);
            for (i, v) in buf_in.iter_mut().enumerate() {
                *v = *p_in.byte_offset(i as isize * s_in);
            }
            let line_in = if direct_in {
                crate::abi::slice(p_in, n_in)
            } else {
                &buf_in
            };
            if direct_out {
                f(line_in, crate::abi::slice_mut(p_out, n_out));
            } else {
                f(line_in, &mut buf_out);
                for (i, v) in buf_out.iter().enumerate() {
                    *p_out.byte_offset(i as isize * s_out) = *v;
                }
            }
        }
        let mut d = ndim;
        loop {
            if d == 0 {
                return;
            }
            d -= 1;
            if d == axis {
                continue;
            }
            idx[d] += 1;
            off_in += input.strides[d];
            off_out += output.strides[d];
            if idx[d] < input.shape[d] {
                break;
            }
            off_in -= idx[d] * input.strides[d];
            off_out -= idx[d] * output.strides[d];
            idx[d] = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cumsum(a: &[f64], b: &mut [f64]) {
        let mut s = 0.0;
        for (x, y) in a.iter().zip(b) {
            s += x;
            *y = s;
        }
    }

    #[test]
    fn strided_axis_in_place_and_negative() {
        let shape = [2isize, 3];
        let mut a: Vec<f64> = (0..6).map(f64::from).collect();
        let st = [24isize, 8];
        let v = Strided {
            ptr: a.as_mut_ptr(),
            shape: &shape,
            strides: &st,
        };
        unsafe { map_lines(v, v, 0, cumsum) };
        assert_eq!(a, [0.0, 1.0, 2.0, 3.0, 5.0, 7.0]);

        let mut b: Vec<f64> = (0..6).map(f64::from).collect();
        let mut out = vec![0.0; 6];
        let neg = [24isize, -8];
        unsafe {
            let i = Strided {
                ptr: b.as_mut_ptr().add(2),
                shape: &shape,
                strides: &neg,
            };
            let o = Strided {
                ptr: out.as_mut_ptr(),
                shape: &shape,
                strides: &st,
            };
            map_lines(i, o, 1, cumsum);
        }
        assert_eq!(out, [2.0, 3.0, 3.0, 5.0, 9.0, 12.0]);
    }

    #[test]
    fn empty_outer_axis_never_calls() {
        let mut a = [0.0f64; 1];
        let v = Strided {
            ptr: a.as_mut_ptr(),
            shape: &[0, 3],
            strides: &[24, 8],
        };
        unsafe { map_lines(v, v, 1, |_: &[f64], _: &mut [f64]| panic!("called")) };
    }
}
