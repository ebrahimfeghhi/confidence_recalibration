// Fixed-point Shrake–Rupley. Count the full and each leave-one-chain-out
// exposure together. A surface point is exposed by chain removal exactly when
// every shell occluding that point belongs to the removed chain.
#include <cmath>
#include <cstdint>
#include <vector>

extern "C" void sample_exposure(
    int n, int chains, int sphere_size, const double* xyz, const double* radii,
    const int32_t* ids, const int32_t* offsets, const int32_t* adjacent,
    const double* sphere, double* full, double* increment) {
    const double factor = 4.0 * std::acos(-1.0) / sphere_size;
    struct Neighbor { double x, y, z, radius2; int chain; };
    std::vector<Neighbor> neighbors;
    std::vector<int> count(chains);
    for (int i = 0; i < n; ++i) {
        neighbors.clear();
        std::fill(count.begin(), count.end(), 0);
        const double r = radii[i];
        for (int k = offsets[i]; k < offsets[i+1]; ++k) {
            const int j = adjacent[k];
            const double x = xyz[3*j] - xyz[3*i], y = xyz[3*j+1] - xyz[3*i+1];
            const double z = xyz[3*j+2] - xyz[3*i+2], s = radii[j];
            const double separation2 = x*x + y*y + z*z;
            if (separation2 < (r+s)*(r+s)) {
                neighbors.push_back({x,y,z,s*s,ids[j]});
            }
        }
        int shown = 0;
        for (int k = 0; k < sphere_size; ++k) {
            const double x = sphere[3*k]*r, y = sphere[3*k+1]*r, z = sphere[3*k+2]*r;
            int blocking_chain = -1;
            for (const auto& neighbor : neighbors) {
                const double dx=x-neighbor.x, dy=y-neighbor.y, dz=z-neighbor.z;
                if (dx*dx + dy*dy + dz*dz >= neighbor.radius2)
                    continue;
                if (neighbor.chain == ids[i] ||
                    (blocking_chain >= 0 && blocking_chain != neighbor.chain)) {
                    blocking_chain = -2;
                    break;
                }
                blocking_chain = neighbor.chain;
            }
            if (blocking_chain == -1)
                ++shown;
            if (blocking_chain >= 0)
                ++count[blocking_chain];
        }
        full[i] = shown*factor*r*r;
        for (int c=0; c<chains; ++c)
            increment[c*n+i] = count[c]*factor*r*r;
    }
}
