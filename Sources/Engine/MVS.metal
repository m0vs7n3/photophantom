#include <metal_stdlib>
using namespace metal;

struct MVSParams {
    float4x4 refToNbr[4];
    float4x4 nbrToRef[4];
    float4 intrinsics;      // fx, fy, cx, cy at MVS buffer resolution
    uint width;
    uint height;
    uint numNbrs;
    uint isObjectMode;
    float minDepth;
    float maxDepth;
    float focusDist;
    float padding;
};

constant sampler linSamp(coord::normalized, filter::linear, address::clamp_to_edge);
constant sampler nearSamp(coord::normalized, filter::nearest, address::clamp_to_edge);

inline float lumaAt(texture2d<float, access::sample> tex, float u, float v, float invW, float invH) {
    float4 c = tex.sample(linSamp, float2((u + 0.5f) * invW, (v + 0.5f) * invH));
    return dot(c.rgb, float3(0.299f, 0.587f, 0.114f));
}

inline float evalZNCC(
    thread float *aPatch,
    float varA,
    texture2d<float, access::sample> nbrTex,
    float centerU,
    float centerV,
    float invW,
    float invH
) {
    float sumB = 0.0f;
    float sumBB = 0.0f;
    float sumAB = 0.0f;
    int idx = 0;
    for (int dy = -2; dy <= 2; ++dy) {
        float nv = (centerV + float(dy) + 0.5f) * invH;
        for (int dx = -2; dx <= 2; ++dx) {
            float nu = (centerU + float(dx) + 0.5f) * invW;
            float4 c = nbrTex.sample(linSamp, float2(nu, nv));
            float b = dot(c.rgb, float3(0.299f, 0.587f, 0.114f));
            sumB += b;
            sumBB += b * b;
            sumAB += aPatch[idx] * b;
            idx++;
        }
    }
    float varB = sumBB - (sumB * sumB) / 25.0f;
    if (varB < 0.0012f) {
        return -1.0f;
    }
    return sumAB / sqrt(varA * varB);
}

kernel void mvs_plane_sweep(
    constant MVSParams &params [[buffer(0)]],
    texture2d<float, access::sample> texRef [[texture(0)]],
    texture2d<float, access::sample> texNbr0 [[texture(1)]],
    texture2d<float, access::sample> texNbr1 [[texture(2)]],
    texture2d<float, access::sample> texNbr2 [[texture(3)]],
    texture2d<float, access::sample> texNbr3 [[texture(4)]],
    texture2d<float, access::read> texPrior [[texture(5)]],
    texture2d<float, access::write> outDepth [[texture(6)]],
    texture2d<float, access::write> outConf [[texture(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) return;

    if (gid.x < 3 || gid.y < 3 || gid.x >= params.width - 3 || gid.y >= params.height - 3 || params.numNbrs == 0) {
        outDepth.write(float4(0.0f), gid);
        outConf.write(float4(0.0f), gid);
        return;
    }

    float z0 = texPrior.read(gid).r;
    if (z0 <= 0.05f || !isfinite(z0)) {
        outDepth.write(float4(0.0f), gid);
        outConf.write(float4(0.0f), gid);
        return;
    }

    float invW = 1.0f / float(params.width);
    float invH = 1.0f / float(params.height);

    // 5x5 reference zero-mean luma patch
    float aPatch[25];
    float sumA = 0.0f;
    int idx = 0;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            float lum = lumaAt(texRef, float(int(gid.x) + dx), float(int(gid.y) + dy), invW, invH);
            aPatch[idx++] = lum;
            sumA += lum;
        }
    }
    float meanA = sumA / 25.0f;
    float varA = 0.0f;
    for (int i = 0; i < 25; ++i) {
        aPatch[i] -= meanA;
        varA += aPatch[i] * aPatch[i];
    }
    // Skip low-texture patches quickly
    if (varA < 0.0016f) {
        outDepth.write(float4(0.0f), gid);
        outConf.write(float4(0.0f), gid);
        return;
    }

    float fx = params.intrinsics.x;
    float fy = params.intrinsics.y;
    float cx = params.intrinsics.z;
    float cy = params.intrinsics.w;
    float rx = (float(gid.x) - cx) / fx;
    float ry = -(float(gid.y) - cy) / fy;
    float3 rayCam = float3(rx, ry, -1.0f);

    float zMin;
    float zMax;
    if (params.isObjectMode != 0) {
        zMin = max(params.minDepth, min(0.45f * z0, max(0.32f, 0.55f * params.focusDist)));
        zMax = min(params.maxDepth, max(1.85f * z0, params.focusDist + 0.35f));
    } else {
        zMin = max(params.minDepth, 0.55f * z0);
        zMax = min(params.maxDepth, 1.75f * z0);
    }
    if (zMax <= zMin + 0.02f) {
        outDepth.write(float4(0.0f), gid);
        outConf.write(float4(0.0f), gid);
        return;
    }

    float invZMin = 1.0f / zMax;
    float invZMax = 1.0f / zMin;
    constexpr int NUM_COARSE = 96;
    float coarseScores[NUM_COARSE];

    int bestK = 0;
    float bestScore = -2.0f;
    float minScore = 2.0f;

    for (int k = 0; k < NUM_COARSE; ++k) {
        float t = float(k) / float(NUM_COARSE - 1);
        float invZ = mix(invZMin, invZMax, t);
        float zk = 1.0f / invZ;
        float4 pCam = float4(rayCam * zk, 1.0f);

        float top1 = -2.0f;
        float top2 = -2.0f;
        int validViews = 0;

        for (uint n = 0; n < params.numNbrs && n < 4; ++n) {
            float4 pN = params.refToNbr[n] * pCam;
            float pz = -pN.z;
            if (pz <= 0.08f) continue;
            float nu = fx * (pN.x / pz) + cx;
            float nv = fy * (-pN.y / pz) + cy;
            if (nu < 2.5f || nu > float(params.width) - 3.5f || nv < 2.5f || nv > float(params.height) - 3.5f) continue;

            float s = -1.0f;
            if (n == 0) s = evalZNCC(aPatch, varA, texNbr0, nu, nv, invW, invH);
            else if (n == 1) s = evalZNCC(aPatch, varA, texNbr1, nu, nv, invW, invH);
            else if (n == 2) s = evalZNCC(aPatch, varA, texNbr2, nu, nv, invW, invH);
            else s = evalZNCC(aPatch, varA, texNbr3, nu, nv, invW, invH);

            if (s > -0.5f) {
                validViews++;
                if (s > top1) {
                    top2 = top1;
                    top1 = s;
                } else if (s > top2) {
                    top2 = s;
                }
            }
        }

        float agg = -1.0f;
        if (validViews >= 2) {
            agg = 0.5f * (top1 + top2);
        } else if (validViews == 1) {
            agg = top1;
        }
        coarseScores[k] = agg;

        if (agg > bestScore) {
            bestScore = agg;
            bestK = k;
        }
        if (agg > -0.9f && agg < minScore) {
            minScore = agg;
        }
    }

    if (bestScore < 0.64f || (bestScore - minScore) < 0.10f) {
        outDepth.write(float4(0.0f), gid);
        outConf.write(float4(0.0f), gid);
        return;
    }

    // Coarse parabolic sub-step + 13-step fine micro-sweep around best peak for sub-cm precision
    float deltaCoarse = 0.0f;
    if (bestK > 0 && bestK < NUM_COARSE - 1) {
        float sL = coarseScores[bestK - 1];
        float sC = coarseScores[bestK];
        float sR = coarseScores[bestK + 1];
        float denom = sL - 2.0f * sC + sR;
        if (fabs(denom) > 1e-4f && sL > -0.5f && sR > -0.5f) {
            deltaCoarse = clamp(0.5f * (sL - sR) / denom, -0.5f, 0.5f);
        }
    }

    float centerInvZ = mix(invZMin, invZMax, (float(bestK) + deltaCoarse) / float(NUM_COARSE - 1));
    float stepInvZ = (invZMax - invZMin) / float(NUM_COARSE - 1);
    float fineMinInvZ = max(invZMin, centerInvZ - 1.25f * stepInvZ);
    float fineMaxInvZ = min(invZMax, centerInvZ + 1.25f * stepInvZ);

    constexpr int NUM_FINE = 13;
    float fineScores[NUM_FINE];
    int fineBestK = 0;
    float fineBestScore = -2.0f;

    for (int f = 0; f < NUM_FINE; ++f) {
        float ft = float(f) / float(NUM_FINE - 1);
        float invZ = mix(fineMinInvZ, fineMaxInvZ, ft);
        float zk = 1.0f / invZ;
        float4 pCam = float4(rayCam * zk, 1.0f);

        float top1 = -2.0f;
        float top2 = -2.0f;
        int validViews = 0;

        for (uint n = 0; n < params.numNbrs && n < 4; ++n) {
            float4 pN = params.refToNbr[n] * pCam;
            float pz = -pN.z;
            if (pz <= 0.08f) continue;
            float nu = fx * (pN.x / pz) + cx;
            float nv = fy * (-pN.y / pz) + cy;
            if (nu < 2.5f || nu > float(params.width) - 3.5f || nv < 2.5f || nv > float(params.height) - 3.5f) continue;

            float s = -1.0f;
            if (n == 0) s = evalZNCC(aPatch, varA, texNbr0, nu, nv, invW, invH);
            else if (n == 1) s = evalZNCC(aPatch, varA, texNbr1, nu, nv, invW, invH);
            else if (n == 2) s = evalZNCC(aPatch, varA, texNbr2, nu, nv, invW, invH);
            else s = evalZNCC(aPatch, varA, texNbr3, nu, nv, invW, invH);

            if (s > -0.5f) {
                validViews++;
                if (s > top1) { top2 = top1; top1 = s; }
                else if (s > top2) { top2 = s; }
            }
        }

        float agg = (validViews >= 2) ? 0.5f * (top1 + top2) : ((validViews == 1) ? top1 : -1.0f);
        fineScores[f] = agg;
        if (agg > fineBestScore) {
            fineBestScore = agg;
            fineBestK = f;
        }
    }

    float fineDelta = 0.0f;
    if (fineBestK > 0 && fineBestK < NUM_FINE - 1) {
        float sL = fineScores[fineBestK - 1];
        float sC = fineScores[fineBestK];
        float sR = fineScores[fineBestK + 1];
        float denom = sL - 2.0f * sC + sR;
        if (fabs(denom) > 1e-4f && sL > -0.5f && sR > -0.5f) {
            fineDelta = clamp(0.5f * (sL - sR) / denom, -0.5f, 0.5f);
        }
    }

    float bestInvZ = mix(fineMinInvZ, fineMaxInvZ, (float(fineBestK) + fineDelta) / float(NUM_FINE - 1));
    float zOut = 1.0f / max(bestInvZ, 1e-4f);

    outDepth.write(float4(zOut), gid);
    outConf.write(float4(max(bestScore, fineBestScore)), gid);
}

kernel void mvs_geometric_consistency(
    constant MVSParams &params [[buffer(0)]],
    texture2d<float, access::read> texDepthRef [[texture(0)]],
    texture2d<float, access::read> texConfRef [[texture(1)]],
    texture2d<float, access::sample> texDepthNbr0 [[texture(2)]],
    texture2d<float, access::sample> texDepthNbr1 [[texture(3)]],
    texture2d<float, access::sample> texDepthNbr2 [[texture(4)]],
    texture2d<float, access::sample> texDepthNbr3 [[texture(5)]],
    texture2d<float, access::write> outVerified [[texture(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) return;

    float zRef = texDepthRef.read(gid).r;
    float conf = texConfRef.read(gid).r;
    if (zRef <= 0.08f || conf < 0.64f) {
        outVerified.write(float4(0.0f), gid);
        return;
    }

    float invW = 1.0f / float(params.width);
    float invH = 1.0f / float(params.height);
    float fx = params.intrinsics.x;
    float fy = params.intrinsics.y;
    float cx = params.intrinsics.z;
    float cy = params.intrinsics.w;

    float3 rayRef = float3((float(gid.x) - cx) / fx, -(float(gid.y) - cy) / fy, -1.0f);
    float4 pRef = float4(rayRef * zRef, 1.0f);

    int agreeCount = 0;
    for (uint n = 0; n < params.numNbrs && n < 4; ++n) {
        float4 pN = params.refToNbr[n] * pRef;
        float pz = -pN.z;
        if (pz <= 0.08f) continue;

        float nu = fx * (pN.x / pz) + cx;
        float nv = fy * (-pN.y / pz) + cy;
        if (nu < 1.0f || nu > float(params.width) - 2.0f || nv < 1.0f || nv > float(params.height) - 2.0f) continue;

        float2 uv = float2((nu + 0.5f) * invW, (nv + 0.5f) * invH);
        float zNbr = 0.0f;
        if (n == 0) zNbr = texDepthNbr0.sample(nearSamp, uv).r;
        else if (n == 1) zNbr = texDepthNbr1.sample(nearSamp, uv).r;
        else if (n == 2) zNbr = texDepthNbr2.sample(nearSamp, uv).r;
        else zNbr = texDepthNbr3.sample(nearSamp, uv).r;

        if (zNbr <= 0.08f) continue;

        float3 rayNbr = float3((nu - cx) / fx, -(nv - cy) / fy, -1.0f);
        float4 pBack = params.nbrToRef[n] * float4(rayNbr * zNbr, 1.0f);
        float bz = -pBack.z;
        if (bz <= 0.08f) continue;

        float bu = fx * (pBack.x / bz) + cx;
        float bv = fy * (-pBack.y / bz) + cy;

        float reprojErr = length(float2(bu - float(gid.x), bv - float(gid.y)));
        float relDepthErr = fabs(bz - zRef) / zRef;
        if (reprojErr <= 1.45f && relDepthErr <= 0.030f) {
            agreeCount++;
        }
    }

    int needed = (params.numNbrs >= 2) ? 2 : 1;
    outVerified.write(float4(agreeCount >= needed ? zRef : 0.0f), gid);
}

kernel void joint_bilateral_depth_filter(
    constant MVSParams &params [[buffer(0)]],
    texture2d<float, access::read> texDepth [[texture(0)]],
    texture2d<float, access::read> texRGB [[texture(1)]],
    texture2d<float, access::write> outDepth [[texture(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= params.width || gid.y >= params.height) return;

    float z0 = texDepth.read(gid).r;
    if (z0 <= 0.05f || !isfinite(z0)) {
        outDepth.write(float4(0.0f), gid);
        return;
    }

    float3 rgb0 = texRGB.read(gid).rgb;
    float sumW = 0.0f;
    float sumZ = 0.0f;
    float maxDiff = max(0.03f, 0.055f * z0);

    for (int dy = -3; dy <= 3; ++dy) {
        int yy = clamp(int(gid.y) + dy, 0, int(params.height) - 1);
        for (int dx = -3; dx <= 3; ++dx) {
            int xx = clamp(int(gid.x) + dx, 0, int(params.width) - 1);
            uint2 pt = uint2(xx, yy);
            float zn = texDepth.read(pt).r;
            if (zn <= 0.05f || fabs(zn - z0) > maxDiff) continue;

            float3 rgbn = texRGB.read(pt).rgb;
            float d2 = float(dx * dx + dy * dy);
            float3 dc = rgbn - rgb0;
            float c2 = dot(dc, dc);
            float w = exp(-d2 / 12.0f - c2 / (2.0f * 0.15f * 0.15f));
            sumW += w;
            sumZ += w * zn;
        }
    }

    outDepth.write(float4(sumW > 1e-4f ? (sumZ / sumW) : z0), gid);
}
