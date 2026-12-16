#pragma once

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace tokens {

inline bool exists(const std::string& p) { return std::ifstream(p).good(); }

inline std::string dirname(const std::string& p) {
  auto s = p.find_last_of('/');
  return s == std::string::npos ? "." : p.substr(0, s);
}

inline std::string repo_root(const char* argv0) {
  std::vector<std::string> cands = {".", ".."};
  if (argv0) {
    std::string d = dirname(argv0);
    cands.push_back(d);
    cands.push_back(d + "/..");
  }
  for (const auto& c : cands) {
    if (exists(c + "/gen_tokens.py")) return c;
  }
  return ".";
}

inline bool load_f32(const std::string& path, std::vector<float>& out, int n) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  out.resize(n);
  in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n) * sizeof(float));
  return static_cast<int>(in.gcount() / sizeof(float)) == n;
}

inline bool load(const char* argv0, int T, int H, int E, std::vector<float>& x,
                 std::vector<float>& W) {
  std::string root = repo_root(argv0);
  std::string tok = root + "/bench/tokens-" + std::to_string(T) + "x" + std::to_string(H) + ".bin";
  std::string w = root + "/bench/W-" + std::to_string(H) + "x" + std::to_string(E) + ".bin";
  if (!exists(tok) || !exists(w)) {
    std::string cmd = "python3 \"" + root + "/gen_tokens.py\" --T " + std::to_string(T) + " --H " +
                      std::to_string(H) + " --E " + std::to_string(E);
    if (std::system(cmd.c_str()) != 0) {
      fprintf(stderr, "gen_tokens.py failed\n");
      return false;
    }
  }
  if (!load_f32(tok, x, T * H) || !load_f32(w, W, H * E)) {
    fprintf(stderr, "failed to load %s or %s\n", tok.c_str(), w.c_str());
    return false;
  }
  return true;
}

}  // namespace tokens
