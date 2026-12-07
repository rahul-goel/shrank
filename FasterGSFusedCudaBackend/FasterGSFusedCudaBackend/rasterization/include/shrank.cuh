// Copyright 2026 The shrank Authors
// SPDX-License-Identifier: Apache-2.0
//
// Modified from Faster-GS (Copyright 2026 The Faster-GS Authors, Apache-2.0), whose SH evaluation and backward
// are adapted from tiny-cuda-nn (https://github.com/NVlabs/tiny-cuda-nn, Copyright (c) 2020-2025, NVIDIA
// CORPORATION, BSD-3-Clause). Modifications: float16 storage of the SH-rest coefficients, the SH optimizer step
// fused into the backward pass, and self-contained vector helpers in place of helper_math.h operators.
//
// shrank: the SH-coefficient optimizer step of 3D Gaussian Splatting, run inside the rasterizer's backward pass.
//
// Header-only. A rasterizer integrates it with three calls, one thread per Gaussian:
//
//   forward,  where the view-dependent color is evaluated:
//       float3 color = shrank::sh_to_color(sh0, sh_rest, rest_stride, idx, mean, cam_position, active_sh_bases);
//
//   backward, for a Gaussian rendered in this view (it has dL/dcolor):
//       float3 dL_dmean_from_color = shrank::backward_and_step(buffers, constants, idx, dL_dcolor,
//                                                              mean, cam_position, active_sh_bases);
//
//   backward, for a Gaussian NOT rendered in this view:
//       shrank::step_invisible(buffers, constants, idx);
//
// backward_and_step replaces the SH part of the backward: it returns the color's contribution to the mean's
// gradient (computed from the PRE-step coefficients) and updates sh0, sh_rest and v in place. No SH gradient
// is written anywhere. Every Gaussian must get exactly one of the two backward calls per optimizer step.
//
// Storage per Gaussian: sh0 3 x float32, sh_rest 15 x 3 x float16, v 1 x float32.
//
// sh_rest storage is row-major [N, rest_stride, 3] float16 by default. A rasterizer with another float16 layout
// (e.g. swizzled) calls the row-level forms sh_to_color_row / backward_and_step_row with its own row accessor:
// any type with `float3 load(int k) const` (widen basis k's 3 values to float32) and `void store(int k, float3)
// const` (round to nearest float16, no stochastic rounding). HalfRow is the default accessor.
#pragma once

#include <cuda_fp16.h>
#include <cmath>

namespace shrank {

    // ---- buffers and per-step constants ---------------------------------------------------------------------

    struct Buffers {
        float3* sh0;                // [N] float32 (an [N, 1, 3] tensor), stepped in place
        __half* sh_rest;            // [N, rest_stride, 3] float16, stepped in place
        float* v;                   // [N] float32: the one second moment per Gaussian, stepped in place
        unsigned int rest_stride;   // SH-rest bases stored per Gaussian (15 for SH degree 3)
    };

    struct StepConstants {
        float step_size_sh0;               // learning rate of sh0 (no first moment: no bias correction 1)
        float step_size_sh_rest;           // learning rate of sh_rest
        float beta2;
        float epsilon;
        float bias_correction2_sqrt_rcp;   // 1 / sqrt(1 - beta2^t)
    };

    // host side: the constants of optimizer step step_count (1-based, incremented once per backward)
    inline StepConstants make_step_constants(const int step_count, const double lr_sh0, const double lr_sh_rest,
                                             const double beta2 = 0.999, const double epsilon = 1e-15)
    {
        StepConstants c;
        c.step_size_sh0 = static_cast<float>(lr_sh0);
        c.step_size_sh_rest = static_cast<float>(lr_sh_rest);
        c.beta2 = static_cast<float>(beta2);
        c.epsilon = static_cast<float>(epsilon);
        c.bias_correction2_sqrt_rcp = static_cast<float>(1.0 / std::sqrt(1.0 - std::pow(beta2, step_count)));
        return c;
    }

    // ---- internals -------------------------------------------------------------------------------------------

    namespace detail {

        // real SH constants
        constexpr float C0 = 0.28209479177387814f;
        constexpr float C1 = 0.48860251190291987f;
        constexpr float C2a = 1.0925484305920792f;
        constexpr float C2b = 0.94617469575755997f;
        constexpr float C2c = 0.31539156525251999f;
        constexpr float C2d = 0.54627421529603959f;
        constexpr float C2e = 1.8923493915151202f;
        constexpr float C3a = 0.59004358992664352f;
        constexpr float C3b = 1.7701307697799304f;
        constexpr float C3c = 2.8906114426405538f;
        constexpr float C3d = 0.45704579946446572f;
        constexpr float C3e = 2.2852289973223288f;
        constexpr float C3f = 1.865881662950577f;
        constexpr float C3g = 1.1195289977703462f;
        constexpr float C3h = 1.4453057213202769f;
        constexpr float C3i = 3.5402615395598609f;
        constexpr float C3j = 4.5704579946446566f;
        constexpr float C3k = 5.597644988851731f;

        // named float3 helpers: no operators and no names helper_math.h puts in the global namespace (dot,
        // normalize, ...), which argument-dependent lookup on float3 would otherwise make ambiguous
        __device__ __forceinline__ float3 add(const float3 a, const float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
        __device__ __forceinline__ float3 sub(const float3 a, const float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
        __device__ __forceinline__ float3 mul(const float s, const float3 a) { return make_float3(s * a.x, s * a.y, s * a.z); }
        __device__ __forceinline__ float dot3(const float3 a, const float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

        // float16 storage: widened to float32 on read, rounded to nearest on write
        __device__ __forceinline__ float3 load(const __half* row, const int k) {
            return make_float3(__half2float(row[3 * k + 0]), __half2float(row[3 * k + 1]), __half2float(row[3 * k + 2]));
        }
        __device__ __forceinline__ void store(__half* row, const int k, const float3 value) {
            row[3 * k + 0] = __float2half_rn(value.x);
            row[3 * k + 1] = __float2half_rn(value.y);
            row[3 * k + 2] = __float2half_rn(value.z);
        }

    }

    // ---- sh_rest row accessor ----------------------------------------------------------------------------------

    // One Gaussian's sh_rest row in the default layout: basis k at row[3 * k + channel], float16
    struct HalfRow {
        __half* row;
        __device__ __forceinline__ float3 load(const int k) const { return detail::load(row, k); }
        __device__ __forceinline__ void store(const int k, const float3 value) const { detail::store(row, k, value); }
    };

    // ---- forward ---------------------------------------------------------------------------------------------

    // view-dependent color 0.5 + C0 * sh0 + sum_k y_k(direction) * sh_rest_k, unclamped (the rasterizer clamps),
    // for one Gaussian whose sh_rest row is read through `row` (see HalfRow)
    template <typename Row>
    __device__ inline float3 sh_to_color_row(
        const float3 sh0,
        const Row& row,
        const float3 position,
        const float3 cam_position,
        const unsigned int active_sh_bases)
    {
        using namespace detail;
        float3 result = add(make_float3(0.5f, 0.5f, 0.5f), mul(C0, sh0));
        if (active_sh_bases > 1) {
            const float3 d = sub(position, cam_position);
            const float inv_norm = rsqrtf(dot3(d, d));
            const float x = d.x * inv_norm, y = d.y * inv_norm, z = d.z * inv_norm;
            result = sub(result, mul(C1 * y, row.load(0)));
            result = add(result, mul(C1 * z, row.load(1)));
            result = sub(result, mul(C1 * x, row.load(2)));
            if (active_sh_bases > 4) {
                const float xx = x * x, yy = y * y, zz = z * z;
                const float xy = x * y, xz = x * z, yz = y * z;
                result = add(result, mul(C2a * xy, row.load(3)));
                result = sub(result, mul(C2a * yz, row.load(4)));
                result = add(result, mul(C2b * zz - C2c, row.load(5)));
                result = sub(result, mul(C2a * xz, row.load(6)));
                result = add(result, mul(C2d * (xx - yy), row.load(7)));
                if (active_sh_bases > 9) {
                    result = add(result, mul(y * (C3a * yy - C3b * xx), row.load(8)));
                    result = add(result, mul(C3c * xy * z, row.load(9)));
                    result = add(result, mul(y * (C3d - C3e * zz), row.load(10)));
                    result = add(result, mul(z * (C3f * zz - C3g), row.load(11)));
                    result = add(result, mul(x * (C3d - C3e * zz), row.load(12)));
                    result = add(result, mul(C3h * z * (xx - yy), row.load(13)));
                    result = add(result, mul(x * (C3b * yy - C3a * xx), row.load(14)));
                }
            }
        }
        return result;
    }

    // the same, default layout: sh_rest is [N, rest_stride, 3] float16
    __device__ inline float3 sh_to_color(
        const float3* __restrict__ sh0,       // [N] float32
        const __half* __restrict__ sh_rest,   // [N, rest_stride, 3] float16
        const unsigned int rest_stride,
        const unsigned int idx,
        const float3 position,
        const float3 cam_position,
        const unsigned int active_sh_bases)
    {
        // the accessor only reads; the cast drops const for the shared HalfRow type
        const HalfRow row{const_cast<__half*>(sh_rest) + static_cast<size_t>(idx) * rest_stride * 3};
        return sh_to_color_row(sh0[idx], row, position, cam_position, active_sh_bases);
    }

    // ---- backward + optimizer step ---------------------------------------------------------------------------

    // A Gaussian rendered in this view, given as its own sh0 and v and its sh_rest row accessor (see HalfRow).
    // grad_color = dL/dcolor. Returns dL/dposition through the view direction (from the pre-step coefficients)
    // and steps sh0, sh_rest (active bands only) and v in place.
    template <typename Row>
    __device__ inline float3 backward_and_step_row(
        float3& sh0,
        const Row& row,
        float& v_state,
        const StepConstants& step,
        const float3 grad_color,
        const float3 position,
        const float3 cam_position,
        const unsigned int active_sh_bases)
    {
        using namespace detail;

        // one second moment per Gaussian: mean of grad^2 over the 3 * active_sh_bases active coefficients, in
        // closed form (sum_k y_k^2 = (active_sh_bases - 1) / 4pi and C0^2 = 1 / 4pi give C0^2 |grad_color|^2 / 3)
        const float mean_grad_sq = (1.0f / 3.0f) * ((C0 * C0) * dot3(grad_color, grad_color));
        const float v = fmaf(step.beta2, v_state - mean_grad_sq, mean_grad_sq);
        v_state = v;
        const float denom_rcp = 1.0f / (sqrtf(v) * step.bias_correction2_sqrt_rcp + step.epsilon);

        // sh0: its gradient is C0 * grad_color
        sh0 = sub(sh0, mul(step.step_size_sh0 * denom_rcp * C0, grad_color));

        // sh_rest: coefficient k's gradient is y_k * grad_color, so row_k -= y_k * s
        const float3 s = mul(step.step_size_sh_rest * denom_rcp, grad_color);
        float3 dcolor_dposition = make_float3(0.0f, 0.0f, 0.0f);
        if (active_sh_bases > 1) {
            const float3 d = sub(position, cam_position);
            const float inv_norm = rsqrtf(dot3(d, d));
            const float x = d.x * inv_norm, y = d.y * inv_norm, z = d.z * inv_norm;

            // degree 1: read (pre-step) for the direction gradient, write back stepped
            const float3 c0 = row.load(0), c1 = row.load(1), c2 = row.load(2);
            float3 grad_direction_x = mul(-C1, c2);
            float3 grad_direction_y = mul(-C1, c0);
            float3 grad_direction_z = mul(C1, c1);
            row.store(0, sub(c0, mul(-C1 * y, s)));
            row.store(1, sub(c1, mul(C1 * z, s)));
            row.store(2, sub(c2, mul(-C1 * x, s)));
            if (active_sh_bases > 4) {
                const float xx = x * x, yy = y * y, zz = z * z;
                const float xy = x * y, xz = x * z, yz = y * z;
                const float3 c3 = row.load(3), c4 = row.load(4), c5 = row.load(5), c6 = row.load(6), c7 = row.load(7);
                grad_direction_x = add(add(add(grad_direction_x, mul(C2a * y, c3)), mul(-C2a * z, c6)), mul(C2a * x, c7));
                grad_direction_y = add(add(add(grad_direction_y, mul(C2a * x, c3)), mul(-C2a * z, c4)), mul(-C2a * y, c7));
                grad_direction_z = add(add(add(grad_direction_z, mul(-C2a * y, c4)), mul(C2e * z, c5)), mul(-C2a * x, c6));
                row.store(3, sub(c3, mul(C2a * xy, s)));
                row.store(4, sub(c4, mul(-C2a * yz, s)));
                row.store(5, sub(c5, mul(C2b * zz - C2c, s)));
                row.store(6, sub(c6, mul(-C2a * xz, s)));
                row.store(7, sub(c7, mul(C2d * (xx - yy), s)));
                if (active_sh_bases > 9) {
                    const float3 c8 = row.load(8), c9 = row.load(9), c10 = row.load(10), c11 = row.load(11);
                    const float3 c12 = row.load(12), c13 = row.load(13), c14 = row.load(14);
                    grad_direction_x = add(grad_direction_x, mul(-C3i * xy, c8));
                    grad_direction_x = add(grad_direction_x, mul(C3c * yz, c9));
                    grad_direction_x = add(grad_direction_x, mul(C3d - C3e * zz, c12));
                    grad_direction_x = add(grad_direction_x, mul(C3c * xz, c13));
                    grad_direction_x = add(grad_direction_x, mul(C3b * (yy - xx), c14));
                    grad_direction_y = add(grad_direction_y, mul(C3b * (yy - xx), c8));
                    grad_direction_y = add(grad_direction_y, mul(C3c * xz, c9));
                    grad_direction_y = add(grad_direction_y, mul(C3d - C3e * zz, c10));
                    grad_direction_y = add(grad_direction_y, mul(-C3c * yz, c13));
                    grad_direction_y = add(grad_direction_y, mul(C3i * xy, c14));
                    grad_direction_z = add(grad_direction_z, mul(C3c * xy, c9));
                    grad_direction_z = add(grad_direction_z, mul(-C3j * yz, c10));
                    grad_direction_z = add(grad_direction_z, mul(C3k * zz - C3g, c11));
                    grad_direction_z = add(grad_direction_z, mul(-C3j * xz, c12));
                    grad_direction_z = add(grad_direction_z, mul(C3h * (xx - yy), c13));
                    row.store(8, sub(c8, mul(y * (C3a * yy - C3b * xx), s)));
                    row.store(9, sub(c9, mul(C3c * xy * z, s)));
                    row.store(10, sub(c10, mul(y * (C3d - C3e * zz), s)));
                    row.store(11, sub(c11, mul(z * (C3f * zz - C3g), s)));
                    row.store(12, sub(c12, mul(x * (C3d - C3e * zz), s)));
                    row.store(13, sub(c13, mul(C3h * z * (xx - yy), s)));
                    row.store(14, sub(c14, mul(x * (C3b * yy - C3a * xx), s)));
                }
            }

            // chain rule through direction = d / |d|
            const float3 grad_direction = make_float3(
                dot3(grad_direction_x, grad_color), dot3(grad_direction_y, grad_color), dot3(grad_direction_z, grad_color));
            const float xx_raw = d.x * d.x, yy_raw = d.y * d.y, zz_raw = d.z * d.z;
            const float xy_raw = d.x * d.y, xz_raw = d.x * d.z, yz_raw = d.y * d.z;
            const float norm_sq = xx_raw + yy_raw + zz_raw;
            dcolor_dposition = mul(rsqrtf(norm_sq * norm_sq * norm_sq), make_float3(
                (yy_raw + zz_raw) * grad_direction.x - xy_raw * grad_direction.y - xz_raw * grad_direction.z,
                -xy_raw * grad_direction.x + (xx_raw + zz_raw) * grad_direction.y - yz_raw * grad_direction.z,
                -xz_raw * grad_direction.x - yz_raw * grad_direction.y + (xx_raw + yy_raw) * grad_direction.z));
        }
        return dcolor_dposition;
    }

    // the same, default layout: Gaussian idx of buffers
    __device__ inline float3 backward_and_step(
        const Buffers& buffers,
        const StepConstants& step,
        const unsigned int idx,
        const float3 grad_color,
        const float3 position,
        const float3 cam_position,
        const unsigned int active_sh_bases)
    {
        const HalfRow row{buffers.sh_rest + static_cast<size_t>(idx) * buffers.rest_stride * 3};
        return backward_and_step_row(buffers.sh0[idx], row, buffers.v[idx], step, grad_color, position, cam_position,
                                     active_sh_bases);
    }

    // A Gaussian NOT rendered in this view: its gradient is zero, so the update is zero (no first moment) and only
    // the second moment decays.
    __device__ __forceinline__ void step_invisible_row(float& v_state, const StepConstants& step)
    {
        v_state *= step.beta2;
    }

    __device__ __forceinline__ void step_invisible(const Buffers& buffers, const StepConstants& step, const unsigned int idx)
    {
        step_invisible_row(buffers.v[idx], step);
    }

}
