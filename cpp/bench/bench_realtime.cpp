#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifdef ISA_MPC_HAS_OPENMP
#include <omp.h>
#endif

#include "isa_mpc/ego/ego_model.hpp"
#include "isa_mpc/prediction/imm_filter.hpp"
#include "isa_mpc/integration/planning_integration.hpp"
#include "isa_mpc/occupancy/polygon_occupancy.hpp"

namespace {

struct Stats {
  double p50 = 0.0;
  double p95 = 0.0;
  double p99 = 0.0;
  double max = 0.0;
};

Stats compute_stats(std::vector<double> vals) {
  if (vals.empty()) return {};
  std::sort(vals.begin(), vals.end());
  auto pct = [&](double q) {
    const double idx = q * static_cast<double>(vals.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = std::min(lo + 1, vals.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
  };
  return {pct(0.50), pct(0.95), pct(0.99), vals.back()};
}

struct ExportedNuPlanScene {
  std::string clip_id;
  std::string scenario_type;
  double dt_s = 0.30;
  int eval_step_idx = 6;
  std::vector<isa_mpc::EgoPose> ego_future;
  std::vector<double> ego_steers;
  std::vector<std::vector<isa_mpc::AgentState>> agent_histories;  // each len = warmup+1
};

std::vector<ExportedNuPlanScene> load_nuplan_export(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs) return {};
  std::vector<ExportedNuPlanScene> scenes;
  int n_scenes = 0;
  ifs >> n_scenes;
  for (int s = 0; s < n_scenes; ++s) {
    ExportedNuPlanScene sc;
    int n_ego = 0, n_agents = 0;
    ifs >> sc.clip_id >> sc.scenario_type >> sc.dt_s >> sc.eval_step_idx >> n_ego >> n_agents;
    sc.ego_future.resize(static_cast<std::size_t>(n_ego));
    for (int i = 0; i < n_ego; ++i) {
      auto& p = sc.ego_future[static_cast<std::size_t>(i)];
      ifs >> p.timestamp >> p.x >> p.y >> p.psi >> p.v_mps >> p.yaw_rate >> p.ax_mps2 >> p.ay_mps2;
    }
    sc.ego_steers.resize(static_cast<std::size_t>(std::max(n_ego - 1, 0)));
    for (std::size_t i = 0; i < sc.ego_steers.size(); ++i) ifs >> sc.ego_steers[i];

    sc.agent_histories.resize(static_cast<std::size_t>(n_agents));
    for (int a = 0; a < n_agents; ++a) {
      std::string aid;
      int n_hist = 0;
      ifs >> aid >> n_hist;
      auto& hist = sc.agent_histories[static_cast<std::size_t>(a)];
      hist.resize(static_cast<std::size_t>(n_hist));
      for (int k = 0; k < n_hist; ++k) {
        auto& st = hist[static_cast<std::size_t>(k)];
        st.agent_id = aid;
        st.frame_id = k;
        ifs >> st.timestamp >> st.x >> st.y >> st.yaw >> st.vx >> st.vy >> st.ax >> st.ay
            >> st.length >> st.width;
      }
    }
    scenes.push_back(std::move(sc));
  }
  return scenes;
}

void run_nuplan_scenes_bench(const std::vector<ExportedNuPlanScene>& scenes,
                             bool enable_parallel,
                             std::ostream& os) {
  using namespace isa_mpc;
  EgoGeometryConfig geom;
  DynamicBicycleModel dyn(geom);
  MultiModalOccupancyBuilder occ_builder;
  DynamicMINCOAdapter minco(geom);
  OTMPCAdapter otmpc(geom, dyn);
  GaeaRTSafetyManager sm(geom, dyn);

  std::vector<double> l1_ms, l2_ms, l3_ms, tot_ms;
  int within_15ms = 0, within_100ms = 0;
  int total_tubes = 0;

  for (const auto& sc : scenes) {
    const int horizon = static_cast<int>(sc.ego_future.size()) - 1;
    const std::size_t n_agents = sc.agent_histories.size();
    std::vector<BayesianIMMFilter> filters;
    filters.reserve(n_agents);
    std::vector<AgentState> current_states(n_agents);

    for (std::size_t a = 0; a < n_agents; ++a) {
      IMMConfig cfg;
      cfg.dt = sc.dt_s;
      cfg.horizon_steps = horizon;
      const double y0 = sc.agent_histories[a][0].y;
      cfg.lane_centers = {y0 - 3.75, y0, y0 + 3.75};
      cfg.lane_bounds = {y0 - 5.625, y0 - 1.875, y0 + 1.875, y0 + 5.625};
      cfg.speed_limits = {std::nullopt, std::nullopt, std::nullopt};
      BayesianIMMFilter f(cfg);
      // Warmup steps 0..eval-1 (excluded from single-cycle timing, matching Python eval)
      for (std::size_t k = 0; k + 1 < sc.agent_histories[a].size(); ++k) {
        f.update_and_predict(sc.agent_histories[a][k]);
      }
      filters.push_back(std::move(f));
      current_states[a] = sc.agent_histories[a].back();
    }

    const double now_t = sc.ego_future[0].timestamp;
    const auto batch =
        run_multi_agent_layer1_layer2(filters, current_states, occ_builder, now_t, enable_parallel);

    const auto t3_start = std::chrono::steady_clock::now();
    const auto bundle = minco.build_constraints(sc.ego_future, batch.occupancies, now_t);
    (void)bundle;
    DynamicEgoState s0{
        sc.ego_future[0].timestamp, sc.ego_future[0].x, sc.ego_future[0].y, sc.ego_future[0].psi,
        sc.ego_future[0].v_mps,     0.0,                sc.ego_future[0].yaw_rate,
        sc.ego_steers.empty() ? 0.0 : sc.ego_steers[0],
        sc.ego_future[0].ax_mps2,   sc.ego_future[0].ay_mps2,
    };
    const auto ot_res =
        otmpc.optimize_or_refine(s0, sc.ego_future, sc.ego_steers, batch.occupancies, now_t, 0.85);
    const auto t3_mid = std::chrono::steady_clock::now();
    const double elapsed_comp = batch.layer1_ms + batch.layer2_ms +
                                std::chrono::duration<double, std::milli>(t3_mid - t3_start).count();
    const auto arb = sm.arbitrate(s0, &ot_res, batch.predictions, batch.occupancies,
                                  now_t, elapsed_comp, sc.dt_s, horizon, 0.85);
    (void)arb;
    const auto t3_end = std::chrono::steady_clock::now();
    const double t3 = std::chrono::duration<double, std::milli>(t3_end - t3_start).count();
    const double tot = batch.layer1_ms + batch.layer2_ms + t3;

    l1_ms.push_back(batch.layer1_ms);
    l2_ms.push_back(batch.layer2_ms);
    l3_ms.push_back(t3);
    tot_ms.push_back(tot);
    total_tubes += static_cast<int>(batch.occupancies.size());
    if (tot <= 15.0) ++within_15ms;
    if (tot <= 100.0) ++within_100ms;
  }

  const auto s1 = compute_stats(l1_ms);
  const auto s2 = compute_stats(l2_ms);
  const auto s3 = compute_stats(l3_ms);
  const auto st = compute_stats(tot_ms);

  os << std::fixed << std::setprecision(4);
  os << "{\n"
     << "      \"n_scenes\": " << scenes.size() << ",\n"
     << "      \"mean_occ_tubes\": "
     << (scenes.empty() ? 0.0 : static_cast<double>(total_tubes) / scenes.size()) << ",\n"
     << "      \"within_15ms_rate\": "
     << (scenes.empty() ? 0.0 : static_cast<double>(within_15ms) / scenes.size()) << ",\n"
     << "      \"within_100ms_rate\": "
     << (scenes.empty() ? 0.0 : static_cast<double>(within_100ms) / scenes.size()) << ",\n"
     << "      \"layer1_ms\": {\"p50\": " << s1.p50 << ", \"p95\": " << s1.p95 << ", \"max\": " << s1.max << "},\n"
     << "      \"layer2_ms\": {\"p50\": " << s2.p50 << ", \"p95\": " << s2.p95 << ", \"max\": " << s2.max << "},\n"
     << "      \"layer3_ms\": {\"p50\": " << s3.p50 << ", \"p95\": " << s3.p95 << ", \"max\": " << s3.max << "},\n"
     << "      \"total_ms\": {\"p50\": " << st.p50 << ", \"p95\": " << st.p95 << ", \"p99\": " << st.p99 << ", \"max\": " << st.max << "}\n"
     << "    }";
}

}  // namespace

int main(int argc, char** argv) {
  using namespace isa_mpc;

  int threads = 1;
#ifdef ISA_MPC_HAS_OPENMP
  threads = omp_get_max_threads();
#endif

  // Scaling benchmark for N = 1, 5, 10, 12, 20 agents (full 5 IMM modes/agent, 15-step horizon)
  EgoGeometryConfig geom;
  DynamicBicycleModel dyn(geom);
  MultiModalOccupancyBuilder occ_builder;
  DynamicMINCOAdapter minco(geom);
  OTMPCAdapter otmpc(geom, dyn);
  GaeaRTSafetyManager sm(geom, dyn);

  const double dt = 0.32;
  const int horizon = 15;
  DynamicEgoState s0_ego{0.0, 0.0, 1.875, 0.0, 27.78, 0.0, 0.0, 0.0};
  const auto ego_states = dyn.rollout(s0_ego, std::vector<double>(horizon, 0.0),
                                      std::vector<double>(horizon, 0.0), dt, 0.85);
  std::vector<EgoPose> nom_poses;
  for (const auto& st : ego_states) nom_poses.push_back(st.to_ego_pose());
  const std::vector<double> nom_steers(horizon, 0.0);

  std::cout << std::fixed << std::setprecision(4);
  std::cout << "{\n";
  std::cout << "  \"omp_max_threads\": " << threads << ",\n";
  std::cout << "  \"scaling_full_stack_ms\": {\n";

  const std::vector<int> ns = {1, 5, 10, 12, 20};
  for (std::size_t ni = 0; ni < ns.size(); ++ni) {
    const int n_agents = ns[ni];
    IMMConfig cfg;
    cfg.dt = dt;
    cfg.horizon_steps = horizon;

    auto bench_mode = [&](bool parallel) {
      std::vector<double> l1s, l2s, l3s, tots;
      int n_tubes = 0;
      const int iters = 20;
      for (int it = 0; it < iters; ++it) {
        std::vector<BayesianIMMFilter> filters(static_cast<std::size_t>(n_agents), BayesianIMMFilter(cfg));
        std::vector<AgentState> cur_states(static_cast<std::size_t>(n_agents));
        for (int a = 0; a < n_agents; ++a) {
          for (int k = 0; k < 5; ++k) {
            AgentState st;
            st.agent_id = "SV_" + std::to_string(a);
            st.timestamp = (k - 4) * dt;
            st.frame_id = k;
            st.x = 30.0 + 18.0 * a + (k - 4) * 20.0 * dt;
            st.y = (a % 2 == 0) ? 5.625 : 9.375;
            st.vx = 20.0;
            st.vy = (a == 0) ? -0.8 : 0.0;
            st.length = 4.5;
            st.width = 1.9;
            if (k < 4) {
              filters[static_cast<std::size_t>(a)].update_and_predict(st);
            } else {
              cur_states[static_cast<std::size_t>(a)] = st;
            }
          }
        }
        const auto batch = run_multi_agent_layer1_layer2(filters, cur_states, occ_builder, 0.0, parallel);
        n_tubes = static_cast<int>(batch.occupancies.size());
        const auto t3_0 = std::chrono::steady_clock::now();
        const auto bundle = minco.build_constraints(nom_poses, batch.occupancies, 0.0);
        (void)bundle;
        const auto ot = otmpc.optimize_or_refine(s0_ego, nom_poses, nom_steers, batch.occupancies, 0.0, 0.85, 0.0, 11.25);
        const auto t3_m = std::chrono::steady_clock::now();
        const double comp = batch.layer1_ms + batch.layer2_ms +
                            std::chrono::duration<double, std::milli>(t3_m - t3_0).count();
        const auto arb = sm.arbitrate(s0_ego, &ot, batch.predictions, batch.occupancies, 0.0, comp, dt, horizon, 0.85);
        (void)arb;
        const auto t3_1 = std::chrono::steady_clock::now();
        const double t3 = std::chrono::duration<double, std::milli>(t3_1 - t3_0).count();
        l1s.push_back(batch.layer1_ms);
        l2s.push_back(batch.layer2_ms);
        l3s.push_back(t3);
        tots.push_back(batch.layer1_ms + batch.layer2_ms + t3);
      }
      return std::tuple{n_tubes, compute_stats(l1s), compute_stats(l2s), compute_stats(l3s), compute_stats(tots)};
    };

    const auto [nt_s, s1_s, s2_s, s3_s, st_s] = bench_mode(false);
    const auto [nt_p, s1_p, s2_p, s3_p, st_p] = bench_mode(true);
    std::cout << "    \"N=" << n_agents << "\": {\n"
              << "      \"n_tubes\": " << nt_s << ",\n"
              << "      \"single_thread_ms\": {\"layer1_p50\": " << s1_s.p50
              << ", \"layer2_p50\": " << s2_s.p50 << ", \"layer3_p50\": " << s3_s.p50
              << ", \"total_p50\": " << st_s.p50 << ", \"total_p95\": " << st_s.p95 << "},\n"
              << "      \"openmp_parallel_ms\": {\"layer1_p50\": " << s1_p.p50
              << ", \"layer2_p50\": " << s2_p.p50 << ", \"layer3_p50\": " << s3_p.p50
              << ", \"total_p50\": " << st_p.p50 << ", \"total_p95\": " << st_p.p95 << "}\n"
              << "    }" << (ni + 1 < ns.size() ? "," : "") << "\n";
  }
  std::cout << "  }";

  if (argc >= 2) {
    const auto scenes = load_nuplan_export(argv[1]);
    if (!scenes.empty()) {
      std::cout << ",\n  \"real_nuplan_24_scenes_replay\": {\n";
      std::cout << "    \"single_thread\": ";
      run_nuplan_scenes_bench(scenes, false, std::cout);
      std::cout << ",\n    \"openmp_parallel\": ";
      run_nuplan_scenes_bench(scenes, true, std::cout);
      std::cout << "\n  }\n";
    } else {
      std::cout << "\n";
    }
  } else {
    std::cout << "\n";
  }
  std::cout << "}\n";
  return 0;
}
