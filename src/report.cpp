// Reads results/results.csv and writes results/gflops.svg (bar chart) plus a speedup table.
// Usage: ./build/report [results/results.csv] [results/gflops.svg]
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::string in = argc > 1 ? argv[1] : "results/results.csv";
    std::string out = argc > 2 ? argv[2] : "results/gflops.svg";
    std::ifstream f(in);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", in.c_str()); return 1; }

    std::map<std::string, std::map<int, std::pair<double, double>>> d;  // version -> N -> (ms, gflops)
    std::set<int> sizes;
    std::string line;
    std::getline(f, line);  // header
    while (std::getline(f, line)) {
        std::stringstream ss(line);
        std::string ver, tok, ms, gf;
        std::getline(ss, ver, ',');
        std::getline(ss, tok, ',');
        int n = std::atoi(tok.c_str());
        std::getline(ss, tok, ',');  // block
        std::getline(ss, tok, ',');  // threads
        std::getline(ss, ms, ',');
        std::getline(ss, gf, ',');
        if (ver.empty() || ver.find("WARNING") != std::string::npos) continue;
        d[ver][n] = {std::atof(ms.c_str()), std::atof(gf.c_str())};
        sizes.insert(n);
    }

    // ---- speedup table over the naive version (or the first version if naive is missing) ----
    std::string base = d.count("1_naive") ? "1_naive" : d.begin()->first;
    std::printf("Speedup over %s (time ratio)\n%-14s", base.c_str(), "version");
    for (int n : sizes) std::printf(" N=%-7d", n);
    std::printf("\n");
    for (auto& [ver, m] : d) {
        std::printf("%-14s", ver.c_str());
        for (int n : sizes) {
            if (m.count(n) && d[base].count(n)) {
                char buf[32];
                std::snprintf(buf, sizeof buf, "%.1fx", d[base][n].first / m[n].first);
                std::printf(" %-10s", buf);
            }
            else std::printf(" %-10s", "-");
        }
        std::printf("\n");
    }

    // ---- SVG grouped bar chart of GFLOPS ----
    double maxg = 1;
    for (auto& [v, m] : d) for (auto& [n, p] : m) maxg = std::max(maxg, p.second);
    const int W = 900, H = 480, L = 70, R = 20, T = 50, B = 90;
    const char* colors[] = {"#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#b07aa1", "#76b7b2"};
    std::ofstream o(out);
    o << "<svg xmlns='http://www.w3.org/2000/svg' width='" << W << "' height='" << H << "' font-family='sans-serif' font-size='12'>\n";
    o << "<rect width='100%' height='100%' fill='white'/>\n";
    o << "<text x='" << W / 2 << "' y='28' text-anchor='middle' font-size='16'>Matrix multiplication: GFLOPS per optimization step</text>\n";
    double plotH = H - T - B, plotW = W - L - R;
    for (int t = 0; t <= 5; ++t) {  // y grid
        double val = maxg * 1.1 * t / 5, y = T + plotH - plotH * t / 5;
        o << "<line x1='" << L << "' y1='" << y << "' x2='" << W - R << "' y2='" << y << "' stroke='#ddd'/>\n";
        o << "<text x='" << L - 8 << "' y='" << y + 4 << "' text-anchor='end'>" << (int)val << "</text>\n";
    }
    int nv = d.size(), ns = sizes.size(), vi = 0;
    double groupW = plotW / nv, barW = groupW * 0.8 / ns;
    for (auto& [ver, m] : d) {
        int si = 0;
        for (int n : sizes) {
            if (m.count(n)) {
                double h = plotH * m[n].second / (maxg * 1.1);
                double x = L + vi * groupW + groupW * 0.1 + si * barW, y = T + plotH - h;
                o << "<rect x='" << x << "' y='" << y << "' width='" << barW - 1 << "' height='" << h << "' fill='" << colors[si % 6] << "'/>\n";
            }
            ++si;
        }
        o << "<text x='" << L + vi * groupW + groupW / 2 << "' y='" << H - B + 20 << "' text-anchor='middle'>" << ver << "</text>\n";
        ++vi;
    }
    int si = 0;
    for (int n : sizes) {  // legend
        o << "<rect x='" << L + si * 90 << "' y='" << H - 35 << "' width='12' height='12' fill='" << colors[si % 6] << "'/>";
        o << "<text x='" << L + si * 90 + 18 << "' y='" << H - 25 << "'>N=" << n << "</text>\n";
        ++si;
    }
    o << "<text x='16' y='" << T + plotH / 2 << "' transform='rotate(-90 16 " << T + plotH / 2 << ")' text-anchor='middle'>GFLOPS (higher is better)</text>\n";
    o << "</svg>\n";
    std::printf("\nWrote %s\n", out.c_str());
    return 0;
}
