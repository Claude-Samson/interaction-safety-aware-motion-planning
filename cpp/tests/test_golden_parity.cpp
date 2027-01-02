#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "isa_mpc/ego/ego_model.hpp"
#include "isa_mpc/prediction/imm_filter.hpp"
#include "isa_mpc/integration/planning_integration.hpp"
#include "isa_mpc/occupancy/polygon_occupancy.hpp"

namespace {

// Minimal zero-dependency helper to extract a JSON double value by exact key.
double extract_json_number(const std::string& json, const std::string& key) {
  const std::string pat = "\"" + key + "\":";
  const auto pos = json.find(pat);
  if (pos == std::string::npos) {
    throw std::runtime_error("Missing key in golden JSON: " + key);
  }
  std::size_t start = pos + pat.size();
  while (start < json.size() && (json[start] == ' ' || json[start] == '\t' || json[start] == '\n')) {
    ++start;
  }
  return std::stod(json.substr(start));
}

// Extract array of [x, y] pairs after key.
std::vector<isa_mpc::Vec2> extract_vertex_array(const std::string& json, const std::string& key) {
  const std::string pat = "\"" + key + "\":";
  const auto pos = json.find(pat);
  if (pos == std::string::npos) throw std::runtime_error("Missing array key: " + key);
  std::size_t cur = json.find('[', pos);
  if (cur == std::string::npos) throw std::runtime_error("Malformed array for key: " + key);
  ++cur;

  std::vector<isa_mpc::Vec2> out;
  while (cur < json.size()) {
    while (cur < json.size() && json[cur] != '[' && json[cur] != ']') ++cur;
    if (cur >= json.size() || json[cur] == ']') break;
    ++cur;  // enter [x, y]
    char* end1 = nullptr;
    const double x = std::strtod(json.c_str() + cur, &end1);
    cur = static_cast<std::size_t>(end1 - json.c_str());
    while (cur < json.size() && (json[cur] == ',' || json[cur] == ' ' || json[cur] == '\n')) ++cur;
    char* end2 = nullptr;
    const double y = std::strtod(json.c_str() + cur, &end2);
    cur = static_cast<std::size_t>(end2 - json.c_str());
    while (cur < json.size() && json[cur] != ']') ++cur;
    if (cur < json.size()) ++cur;
    out.push_back({x, y});
  }
  return out;
}

bool check_close(const std::string& label, double got, double expected, double atol = 1e-6) {
  const double err = std::abs(got - expected);
  if (err > atol) {
    std::cerr << "[FAIL] " << label << ": got=" << std::setprecision(10) << got
              << " expected=" << expected << " err=" << err << " > atol=" << atol << "\n";
    return false;
  }
  std::cout << "[PASS] " << label << ": got=" << std::setprecision(8) << got
            << " expected=" << expected << " (err=" << std::scientific << std::setprecision(2)
            << err << std::fixed << ")\n";
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string json_path =
      (argc >= 2) ? argv[1] : "../docs/results/v1_0_cpp17_golden_vectors.json";
  std::ifstream ifs(json_path);
  if (!ifs) {
    std::cerr << "Cannot open golden vector file: " << json_path << "\n";
    return 2;
  }
  std::ostringstream oss;
  oss << ifs.rdbuf();
  const std::string json = oss.str();

  using namespace isa_mpc;
  bool ok = true;

  // 1. Layer 1: Bayesian IMM 5-step input matching golden_vectors.py
  IMMConfig imm_cfg;
  imm_cfg.dt = 0.32;
  imm_cfg.horizon_steps = 10;
  BayesianIMMFilter imm(imm_cfg);

  std::vector<AgentState> states;
  AgentPrediction pred;
  for (int k = 0; k < 5; ++k) {
    AgentState st;
    st.agent_id = "GV_SV";
    st.timestamp = std::round(k * 0.32 * 1e6) / 1e6;
    st.frame_id = k;
    st.x = 30.0 + k * 18.0 * 0.32;
    st.y = 5.625 - 0.35 * k;
    st.yaw = -0.06;
    st.vx = 18.0;
    st.vy = -1.1;
    st.length = 4.5;
    st.width = 1.9;
    states.push_back(st);
    pred = imm.update_and_predict(st);
  }

  for (const auto& mp : pred.modes) {
    const std::string name = behavior_mode_name(mp.mode_id);
    ok &= check_close("IMM.prob." + name, mp.probability, extract_json_number(json, name), 1e-6);
  }

  const ModePrediction* map_mode = &pred.modes[0];
  for (const auto& mp : pred.modes) {
    if (mp.probability > map_mode->probability) map_mode = &mp;
  }
  const auto map_pos = json.find("\"map_final_xy\":");
  const auto b1 = json.find('[', map_pos);
  char* e1 = nullptr;
  const double exp_map_x = std::strtod(json.c_str() + b1 + 1, &e1);
  while (*e1 == ',' || *e1 == ' ' || *e1 == '\n') ++e1;
  const double exp_map_y = std::strtod(e1, nullptr);
  ok &= check_close("IMM.map_final_x", map_mode->trajectory.back()[0], exp_map_x, 1e-5);
  ok &= check_close("IMM.map_final_y", map_mode->trajectory.back()[3], exp_map_y, 1e-5);

  // 2. Layer 2: SAT distance & Occupancy vertices
  const Polygon2D poly_a = oriented_box_polygon(0.0, 0.0, 0.25, 4.8, 1.9);
  const Polygon2D poly_b = oriented_box_polygon(9.0, 1.5, -0.15, 4.5, 1.9);
  const double sat_dist = polygon_min_distance(poly_a, poly_b);
  ok &= check_close("SAT.distance_m", sat_dist, extract_json_number(json, "sat_distance_m"), 1e-6);

  MultiModalOccupancyBuilder occ_builder;
  const auto tubes = occ_builder.build(pred, states.back(), states.back().timestamp);
  ok &= check_close("OCC.n_tubes", static_cast<double>(tubes.size()),
                    extract_json_number(json, "n_occ_tubes"), 1e-9);

  const auto exp_verts = extract_vertex_array(json, "first_tube_t0_vertices");
  if (tubes[0].occupancy_polygons[0].size() != exp_verts.size()) {
    std::cerr << "[FAIL] OCC.first_tube_t0_vertices count mismatch: got="
              << tubes[0].occupancy_polygons[0].size() << " expected=" << exp_verts.size() << "\n";
    ok = false;
  } else {
    double max_v_err = 0.0;
    for (std::size_t i = 0; i < exp_verts.size(); ++i) {
      max_v_err = std::max(max_v_err, std::abs(tubes[0].occupancy_polygons[0][i].x - exp_verts[i].x));
      max_v_err = std::max(max_v_err, std::abs(tubes[0].occupancy_polygons[0][i].y - exp_verts[i].y));
    }
    ok &= check_close("OCC.first_tube_t0_max_vertex_err", max_v_err, 0.0, 1e-5);
  }

  // 3. Layer 2: Passenger Car Kinematic & 100 km/h Dynamic Rollouts
  EgoGeometryConfig geom;
  KinematicBicycleModel kin(geom);
  const auto kin_poses = kin.rollout({0.0, 0.0, 0.0, 0.0, 6.0},
                                     std::vector<double>(5, 6.0),
                                     std::vector<double>(5, 0.25), 0.2);
  const auto kin_sec = json.substr(json.find("\"layer2_ego_kinematic_final\""));
  ok &= check_close("EGO.kin.x", kin_poses.back().x, extract_json_number(kin_sec, "x"), 1e-6);
  ok &= check_close("EGO.kin.y", kin_poses.back().y, extract_json_number(kin_sec, "y"), 1e-6);
  ok &= check_close("EGO.kin.psi", kin_poses.back().psi, extract_json_number(kin_sec, "psi"), 1e-6);

  DynamicBicycleModel dyn(geom);
  DynamicEgoState s0_dyn{0.0, 0.0, 1.875, 0.0, 27.78, 0.0, 0.0, 0.0};
  const auto dyn_states = dyn.rollout(s0_dyn, std::vector<double>(5, 0.0),
                                      std::vector<double>(5, 0.010), 0.2, 0.85);
  const auto dyn_sec = json.substr(json.find("\"layer2_ego_dynamic_100kmh_final\""));
  ok &= check_close("EGO.dyn.x", dyn_states.back().x, extract_json_number(dyn_sec, "x"), 1e-5);
  ok &= check_close("EGO.dyn.y", dyn_states.back().y, extract_json_number(dyn_sec, "y"), 1e-5);
  ok &= check_close("EGO.dyn.psi", dyn_states.back().psi, extract_json_number(dyn_sec, "psi"), 1e-6);
  ok &= check_close("EGO.dyn.vx", dyn_states.back().vx, extract_json_number(dyn_sec, "vx"), 1e-6);
  ok &= check_close("EGO.dyn.ay", dyn_states.back().ay, extract_json_number(dyn_sec, "ay"), 1e-5);

  // 4. Layer 3: Safety Arbitration
  std::vector<EgoPose> dyn_poses;
  for (const auto& s : dyn_states) dyn_poses.push_back(s.to_ego_pose());
  OTMPCAdapter otmpc(geom, dyn);
  GaeaRTSafetyManager sm(geom, dyn);
  const auto ot_res = otmpc.optimize_or_refine(s0_dyn, dyn_poses, std::vector<double>(5, 0.010),
                                               {}, 0.0, 0.85);
  const auto arb = sm.arbitrate(s0_dyn, &ot_res, {}, {}, 0.0, 10.0, 0.2, 5, 0.85);
  if (std::string(safety_action_name(arb.action)) != "execute_nominal" || arb.mrm_triggered ||
      !arb.health_report.healthy) {
    std::cerr << "[FAIL] Layer 3 arbitration mismatch\n";
    ok = false;
  } else {
    std::cout << "[PASS] Layer3.arbitration: execute_nominal, mrm=false, healthy=true\n";
  }

  // 5. OpenMP Parallel vs Serial Exact Bitwise Parity across 12 agents
  std::vector<BayesianIMMFilter> f_ser(12, BayesianIMMFilter(imm_cfg));
  std::vector<BayesianIMMFilter> f_par(12, BayesianIMMFilter(imm_cfg));
  std::vector<AgentState> batch_states(12, states.back());
  for (int i = 0; i < 12; ++i) {
    batch_states[i].agent_id = "PAR_" + std::to_string(i);
    batch_states[i].x += 12.0 * i;
    for (int k = 0; k < 4; ++k) {
      AgentState w = states[k];
      w.agent_id = batch_states[i].agent_id;
      w.x += 12.0 * i;
      f_ser[i].update_and_predict(w);
      f_par[i].update_and_predict(w);
    }
  }
  const auto res_ser = run_multi_agent_layer1_layer2(f_ser, batch_states, occ_builder, states.back().timestamp, false);
  const auto res_par = run_multi_agent_layer1_layer2(f_par, batch_states, occ_builder, states.back().timestamp, true);
  if (res_ser.occupancies.size() != res_par.occupancies.size()) {
    std::cerr << "[FAIL] Parallel vs serial occupancy tube count mismatch\n";
    ok = false;
  } else {
    double max_p_diff = 0.0;
    for (std::size_t i = 0; i < 12; ++i) {
      for (std::size_t m = 0; m < kNumModes; ++m) {
        max_p_diff = std::max(max_p_diff,
                              std::abs(res_ser.predictions[i].modes[m].probability -
                                       res_par.predictions[i].modes[m].probability));
      }
    }
    ok &= check_close("OpenMP.parallel_vs_serial_max_diff", max_p_diff, 0.0, 1e-12);
  }

  std::cout << (ok ? "\nALL GOLDEN VECTOR PARITY CHECKS PASSED!\n" : "\nPARITY FAILED!\n");
  return ok ? 0 : 1;
}
