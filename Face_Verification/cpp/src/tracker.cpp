#include "fr_module/tracker.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "fr_module/ort_utils.hpp"

namespace fr {

KalmanBoxFilter::KalmanBoxFilter(const std::array<float, 4>& bbox) {
    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j < 7; ++j) {
            P_[i][j] = (i == j) ? 1.0f : 0.0f;
        }
    }

    std::array<float, 4> z = to_z(bbox);
    x_ = {z[0], z[1], z[2], z[3], 0.0f, 0.0f, 0.0f};
}

std::array<float, 4> KalmanBoxFilter::predict() {
    if (x_[6] + x_[2] <= 0.0f) {
        x_[6] = 0.0f;
    }
    x_[0] += x_[4];
    x_[1] += x_[5];
    x_[2] += x_[6];

    float FP[7][7];
    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j < 7; ++j) {
            FP[i][j] = P_[i][j] + (i < 3 ? P_[i + 4][j] : 0.0f);
        }
    }
    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j < 7; ++j) {
            P_[i][j] = FP[i][j] + (j < 3 ? FP[i][j + 4] : 0.0f);
        }
    }
    for (int i = 0; i < 4; ++i) P_[i][i] += 1e-2f;
    for (int i = 4; i < 7; ++i) P_[i][i] += 3e-3f;

    return from_z({x_[0], x_[1], x_[2], x_[3]});
}

std::array<float, 4> KalmanBoxFilter::update(const std::array<float, 4>& bbox) {
    std::array<float, 4> z = to_z(bbox);
    float S[4][4];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            S[i][j] = P_[i][j] + (i == j ? 1e-1f : 0.0f);
        }
    }
    float S_inv[4][4];
    invert_4x4(S, S_inv);

    float K[7][4] = {{0}};
    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j < 4; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < 4; ++k) {
                acc += P_[i][k] * S_inv[k][j];
            }
            K[i][j] = acc;
        }
    }

    float y[4] = {z[0] - x_[0], z[1] - x_[1], z[2] - x_[2], z[3] - x_[3]};
    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j < 4; ++j) {
            x_[i] += K[i][j] * y[j];
        }
    }

    float P_new[7][7];
    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j < 7; ++j) {
            float kp = 0.0f;
            for (int k = 0; k < 4; ++k) {
                kp += K[i][k] * P_[k][j];
            }
            P_new[i][j] = P_[i][j] - kp;
        }
    }
    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j < 7; ++j) {
            P_[i][j] = P_new[i][j];
        }
    }

    return from_z({x_[0], x_[1], x_[2], x_[3]});
}

std::array<float, 4> KalmanBoxFilter::to_z(const std::array<float, 4>& b) {
    float w = std::max(1.0f, b[2] - b[0]);
    float h = std::max(1.0f, b[3] - b[1]);
    return {b[0] + 0.5f * w, b[1] + 0.5f * h, w * h, w / h};
}

std::array<float, 4> KalmanBoxFilter::from_z(const std::array<float, 4>& z) {
    float cx = z[0], cy = z[1];
    float s = std::max(1.0f, z[2]);
    float r = std::max(0.1f, z[3]);
    float w = std::sqrt(s * r);
    float h = s / std::max(1.0f, w);
    return {cx - 0.5f * w, cy - 0.5f * h, cx + 0.5f * w, cy + 0.5f * h};
}

void KalmanBoxFilter::invert_4x4(const float A[4][4], float inv[4][4]) {
    float M[4][8];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            M[i][j] = A[i][j];
            M[i][j + 4] = (i == j) ? 1.0f : 0.0f;
        }
    }
    for (int col = 0; col < 4; ++col) {
        int piv = col;
        float maxv = std::fabs(M[col][col]);
        for (int r = col + 1; r < 4; ++r) {
            if (std::fabs(M[r][col]) > maxv) {
                maxv = std::fabs(M[r][col]);
                piv = r;
            }
        }
        if (piv != col) {
            for (int c = 0; c < 8; ++c) std::swap(M[col][c], M[piv][c]);
        }
        float d = 1.0f / std::max(1e-8f, M[col][col]);
        for (int c = 0; c < 8; ++c) M[col][c] *= d;
        for (int r = 0; r < 4; ++r) {
            if (r == col) continue;
            float f = M[r][col];
            for (int c = 0; c < 8; ++c) M[r][c] -= f * M[col][c];
        }
    }
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            inv[i][j] = M[i][j + 4];
        }
    }
}

std::vector<int> solve_hungarian(const std::vector<std::vector<float>>& cost) {
    const int n = static_cast<int>(cost.size());
    if (n == 0) return {};
    const int m = static_cast<int>(cost[0].size());
    if (m == 0) return std::vector<int>(n, -1);

    if (n > m) {
        std::vector<std::vector<float>> trans(m, std::vector<float>(n));
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < m; ++j)
                trans[j][i] = cost[i][j];
        auto col_to_row = solve_hungarian(trans);
        std::vector<int> row_to_col(n, -1);
        for (int j = 0; j < m; ++j) {
            if (col_to_row[j] >= 0) row_to_col[col_to_row[j]] = j;
        }
        return row_to_col;
    }

    constexpr float kInf = 1e18f;
    std::vector<float> u(n + 1, 0.0f), v(m + 1, 0.0f);
    std::vector<int> p(m + 1, 0), way(m + 1, 0);

    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<float> minv(m + 1, kInf);
        std::vector<uint8_t> used(m + 1, 0);
        do {
            used[j0] = 1;
            int i0 = p[j0], j1 = 0;
            float delta = kInf;
            for (int j = 1; j <= m; ++j) {
                if (!used[j]) {
                    float cur = cost[i0 - 1][j - 1] - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for (int j = 0; j <= m; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);
        do {
            int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0);
    }

    std::vector<int> assign(n, -1);
    for (int j = 1; j <= m; ++j) {
        if (p[j] > 0) assign[p[j] - 1] = j - 1;
    }
    return assign;
}

FaceTrack::FaceTrack(const FaceDetection& det, int fid)
    : track_id(next_id++),
      kf(det.bbox),
      bbox(det.bbox),
      raw_bbox(det.bbox),
      score(det.score),
      landmarks(det.landmarks),
      tracked(true),
      frame_id(fid),
      time_since_update(0),
      hits(1) {}

void FaceTrack::predict() {
    bbox = kf.predict();
    time_since_update++;
}

void FaceTrack::update(const FaceDetection& det, int fid) {
    bbox = kf.update(det.bbox);
    raw_bbox = det.bbox;
    score = det.score;
    landmarks = det.landmarks;
    tracked = true;
    frame_id = fid;
    time_since_update = 0;
    hits++;
}

ByteTracker::ByteTracker(const PipelineConfig& cfg) : cfg_(cfg) {}

std::vector<FaceTrack> ByteTracker::update(const std::vector<FaceDetection>& detections) {
    frame_id_++;
    std::vector<FaceDetection> dets_high, dets_low;
    for (const auto& d : detections) {
        if (d.score >= cfg_.track_high_thresh) {
            dets_high.push_back(d);
        } else if (d.score >= cfg_.track_low_thresh) {
            dets_low.push_back(d);
        }
    }

    std::vector<FaceTrack> pool;
    pool.reserve(tracked_.size() + lost_.size());
    for (auto& t : tracked_) pool.push_back(std::move(t));
    for (auto& t : lost_) pool.push_back(std::move(t));
    for (auto& t : pool) t.predict();

    std::vector<std::pair<int, int>> m1;
    std::vector<int> u_pool, u_high;
    match(pool, dets_high, cfg_.match_iou_thresh, true, m1, u_pool, u_high);

    std::vector<FaceTrack> next_tracked;
    next_tracked.reserve(pool.size() + dets_high.size());
    for (auto [ti, di] : m1) {
        pool[ti].update(dets_high[di], frame_id_);
        next_tracked.push_back(std::move(pool[ti]));
    }

    std::vector<FaceTrack> rem_active, still_lost;
    for (int ti : u_pool) {
        if (pool[ti].tracked) rem_active.push_back(std::move(pool[ti]));
        else still_lost.push_back(std::move(pool[ti]));
    }

    std::vector<std::pair<int, int>> m2;
    std::vector<int> u_rem, u_low_unused;
    match(rem_active, dets_low, std::max(0.15f, cfg_.match_iou_thresh), true,
          m2, u_rem, u_low_unused);
    for (auto [ti, di] : m2) {
        rem_active[ti].update(dets_low[di], frame_id_);
        next_tracked.push_back(std::move(rem_active[ti]));
    }

    std::vector<FaceTrack> next_lost;
    for (int ri : u_rem) {
        rem_active[ri].tracked = false;
        next_lost.push_back(std::move(rem_active[ri]));
    }
    for (auto& sl : still_lost) {
        next_lost.push_back(std::move(sl));
    }

    for (int di : u_high) {
        if (dets_high[di].score >= cfg_.new_track_thresh) {
            next_tracked.emplace_back(dets_high[di], frame_id_);
        }
    }

    tracked_ = std::move(next_tracked);
    lost_.clear();
    for (auto& t : next_lost) {
        if (t.time_since_update <= cfg_.max_frames_lost) {
            lost_.push_back(std::move(t));
        }
    }

    std::vector<FaceTrack> confirmed;
    confirmed.reserve(tracked_.size());
    for (const auto& t : tracked_) {
        if (t.hits >= cfg_.min_track_hits) {
            confirmed.push_back(t);
        }
    }
    return confirmed;
}

void ByteTracker::match(const std::vector<FaceTrack>& tracks,
                        const std::vector<FaceDetection>& dets,
                        float iou_thresh,
                        bool allow_dist_fallback,
                        std::vector<std::pair<int, int>>& matches,
                        std::vector<int>& u_trk,
                        std::vector<int>& u_det) const {
    matches.clear();
    u_trk.clear();
    u_det.clear();
    const int nt = static_cast<int>(tracks.size());
    const int nd = static_cast<int>(dets.size());
    if (nt == 0 || nd == 0) {
        for (int i = 0; i < nt; ++i) u_trk.push_back(i);
        for (int j = 0; j < nd; ++j) u_det.push_back(j);
        return;
    }

    constexpr float kInvalidCost = 1e6f;
    std::vector<std::vector<float>> cost(nt, std::vector<float>(nd, kInvalidCost));
    for (int i = 0; i < nt; ++i) {
        const auto& tb = tracks[i].bbox;
        float tw = std::max(1.0f, tb[2] - tb[0]);
        float th = std::max(1.0f, tb[3] - tb[1]);
        float tcx = 0.5f * (tb[0] + tb[2]);
        float tcy = 0.5f * (tb[1] + tb[3]);
        float area_t = tw * th;

        for (int j = 0; j < nd; ++j) {
            const auto& db = dets[j].bbox;
            float iou = bbox_iou(tb, db);
            if (iou >= iou_thresh) {
                cost[i][j] = -iou;
            } else if (allow_dist_fallback) {
                float dw = std::max(1.0f, db[2] - db[0]);
                float dh = std::max(1.0f, db[3] - db[1]);
                float dcx = 0.5f * (db[0] + db[2]);
                float dcy = 0.5f * (db[1] + db[3]);
                float area_ratio = (dw * dh) / std::max(1.0f, area_t);
                float max_dim = std::max({tw, th, dw, dh});
                float dist = std::hypot(dcx - tcx, dcy - tcy);
                float max_dist = cfg_.center_dist_thresh_mult * max_dim;
                if (area_ratio >= 0.4f && area_ratio <= 2.5f && dist <= max_dist) {
                    cost[i][j] = 0.1f + dist / std::max(1.0f, max_dist);
                }
            }
        }
    }

    std::vector<int> assign = solve_hungarian(cost);
    std::vector<uint8_t> det_used(nd, 0);
    for (int i = 0; i < nt; ++i) {
        int j = assign[i];
        if (j >= 0 && cost[i][j] < 1e5f) {
            matches.emplace_back(i, j);
            det_used[j] = 1;
        } else {
            u_trk.push_back(i);
        }
    }
    for (int j = 0; j < nd; ++j) {
        if (!det_used[j]) u_det.push_back(j);
    }
}

}  // namespace fr
