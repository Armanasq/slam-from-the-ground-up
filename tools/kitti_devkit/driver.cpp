// Calls the official KITTI devkit (evaluate_odometry.cpp, read in place, not copied) on one pair of pose files.
// Build: g++ -O2 -I$DEVKIT -o kitti_eval driver.cpp $DEVKIT/matrix.cpp   (DEVKIT = .../devkit/cpp)
// Usage: kitti_eval gt.txt est.txt out.txt   -> out.txt rows: first_frame r_err t_err len speed (the devkit's format)
// the public mail.h has no finalize(); the devkit main that calls it is never used here
#define finalize(...) msg("%s", "")
#define main devkit_main
#include "evaluate_odometry.cpp"
#undef main
int main(int argc, char **argv) {
  if (argc != 4) { printf("usage: kitti_eval gt.txt est.txt out.txt\n"); return 2; }
  vector<Matrix> gt = loadPoses(argv[1]), est = loadPoses(argv[2]);
  if (gt.empty() || gt.size() != est.size()) { printf("pose count mismatch %zu %zu\n", gt.size(), est.size()); return 1; }
  vector<errors> err = calcSequenceErrors(gt, est);
  saveSequenceErrors(err, argv[3]);
  double t = 0, r = 0; for (auto &e : err) { t += e.t_err; r += e.r_err; }
  printf("%zu segments, mean t_err %.9f, mean r_err %.9f\n", err.size(), t / err.size(), r / err.size());
  return 0;
}
