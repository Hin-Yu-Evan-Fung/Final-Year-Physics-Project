#include "core/lattice.hpp"
#include "core/utils.hpp"

#include <algorithm>
#include <gtest/gtest.h>
#include <limits>

using namespace hpmc;

namespace {

Lattice random_lat(PRNG &rng) {
  const double ax = rng.random_double(2.0, 10.0);
  const double by = rng.random_double(2.0, 10.0);
  Vec3 a{ax, 0.0, 0.0};
  Vec3 b{rng.random_double(-0.5, 0.5) * ax, by, 0.0};
  Vec3 c{rng.random_double(-0.5, 0.5) * ax, rng.random_double(-0.5, 0.5) * by,
         rng.random_double(2.0, 10.0)};

  return Lattice::from_upper_triangular(a, b, c);
}

Vec3 random_vec3(PRNG &rng) {
  return {rng.random_double(-50.0, 50.0), rng.random_double(-50.0, 50.0),
          rng.random_double(-50.0, 50.0)};
}

} // namespace

TEST(LatticeTest, RejectsTiltBeyondReducedBounds) {
  const Vec3 a{8.0, 0.0, 0.0};
  const Vec3 b{0.0, 8.0, 0.0};
  const Vec3 c{0.0, 0.0, 8.0};

  EXPECT_THROW(Lattice::from_upper_triangular(a, {4.01, 8.0, 0.0}, c),
               std::invalid_argument);
  EXPECT_THROW(Lattice::from_upper_triangular(a, b, {4.01, 0.0, 8.0}),
               std::invalid_argument);
  EXPECT_THROW(Lattice::from_upper_triangular(a, b, {0.0, 4.01, 8.0}),
               std::invalid_argument);

  EXPECT_NO_THROW(
      Lattice::from_upper_triangular(a, {4.0, 8.0, 0.0}, {4.0, 4.0, 8.0}));
}

TEST(LatticeTest, RoundTrip) {
  PRNG rng(12345);

  for (unsigned iter = 0; iter < 1000; ++iter) {
    auto lat = random_lat(rng);

    Vec3 r = random_vec3(rng);
    Vec3 r_back = lat.to_cart(lat.to_frac(r));
    EXPECT_NEAR(r_back.x, r.x, 1e-11);
    EXPECT_NEAR(r_back.y, r.y, 1e-11);
    EXPECT_NEAR(r_back.z, r.z, 1e-11);
  }
}

TEST(LatticeTest, Wrap) {
  PRNG rng(12345);

  for (unsigned iter = 0; iter < 1000; ++iter) {
    auto lat = random_lat(rng);

    Vec3 r = random_vec3(rng);

    // Correct wrapping
    Vec3 wrapped = lat.wrap(r);
    Vec3 s_wrapped = lat.to_frac(wrapped);
    EXPECT_GE(s_wrapped.x, 0.0);
    EXPECT_LT(s_wrapped.x, 1.0);
    EXPECT_GE(s_wrapped.y, 0.0);
    EXPECT_LT(s_wrapped.y, 1.0);
    EXPECT_GE(s_wrapped.z, 0.0);
    EXPECT_LT(s_wrapped.z, 1.0);

    int nx = rng.random_index(10);
    int ny = rng.random_index(10);
    int nz = rng.random_index(10);

    // Preserves periodicity
    Vec3 shifted = r + lat.a * nx - lat.b * ny + lat.c * nz;
    Vec3 wrapped_shifted = lat.wrap(shifted);
    EXPECT_NEAR(wrapped_shifted.x, wrapped.x, 1e-11);
    EXPECT_NEAR(wrapped_shifted.y, wrapped.y, 1e-11);
    EXPECT_NEAR(wrapped_shifted.z, wrapped.z, 1e-11);
  }
}

TEST(LatticeTest, MinImg) {
  PRNG rng(12345);

  for (unsigned iter = 0; iter < 1000; ++iter) {
    auto lat = random_lat(rng);

    int nx = rng.random_index(10);
    int ny = rng.random_index(10);
    int nz = rng.random_index(10);

    Vec3 r1 = random_vec3(rng);
    Vec3 r2 = random_vec3(rng);
    Vec3 r1_shifted = r1 + lat.a * nx - lat.b * ny + lat.c * nz;

    Vec3 diff = lat.min_img(r2 - r1);
    Vec3 diff_neg = lat.min_img(r1 - r2);
    Vec3 diff_shifted = lat.min_img(r2 - r1_shifted);

    EXPECT_DOUBLE_EQ(diff.x, -diff_neg.x);
    EXPECT_DOUBLE_EQ(diff.y, -diff_neg.y);
    EXPECT_DOUBLE_EQ(diff.z, -diff_neg.z);

    EXPECT_NEAR(diff.x, diff_shifted.x, 1e-11);
    EXPECT_NEAR(diff.y, diff_shifted.y, 1e-11);
    EXPECT_NEAR(diff.z, diff_shifted.z, 1e-11);
  }
}

TEST(LatticeTest, MinImgDistanceMatchesBruteForceWithinCutoff) {
  PRNG rng(314159);

  for (unsigned iter = 0; iter < 300; ++iter) {
    const auto lat = random_lat(rng);
    const Vec3 widths = lat.perp_widths();
    const double cutoff = 0.499 * std::min({widths.x, widths.y, widths.z});

    Vec3 dr = random_vec3(rng);
    dr /= dr.norm();
    dr *= rng.random_double(0.0, 1.5) * cutoff;
    dr += lat.a * (static_cast<int>(rng.random_index(9)) - 4);
    dr += lat.b * (static_cast<int>(rng.random_index(9)) - 4);
    dr += lat.c * (static_cast<int>(rng.random_index(9)) - 4);

    Vec3 fractional = lat.to_frac(dr);
    fractional.x -= std::round(fractional.x);
    fractional.y -= std::round(fractional.y);
    fractional.z -= std::round(fractional.z);

    double brute_force_dist2 = std::numeric_limits<double>::infinity();
    for (int nx = -3; nx <= 3; ++nx) {
      for (int ny = -3; ny <= 3; ++ny) {
        for (int nz = -3; nz <= 3; ++nz) {
          const Vec3 candidate = lat.to_cart(
              {fractional.x - nx, fractional.y - ny, fractional.z - nz});
          brute_force_dist2 = std::min(brute_force_dist2, candidate.norm2());
        }
      }
    }

    const double min_img_dist2 = lat.min_img(dr).norm2();
    const bool min_img_overlap = min_img_dist2 < cutoff * cutoff;
    const bool brute_force_overlap = brute_force_dist2 < cutoff * cutoff;
    ASSERT_EQ(min_img_overlap, brute_force_overlap)
        << "iteration " << iter << ", cutoff " << cutoff;
    if (brute_force_overlap) {
      ASSERT_NEAR(min_img_dist2, brute_force_dist2, 1e-11)
          << "iteration " << iter << ", cutoff " << cutoff;
    }
  }
}

TEST(LatticeTest, PerpendicularWidths) {
  PRNG rng(12345);

  for (unsigned iter = 0; iter < 1000; ++iter) {
    auto lat = random_lat(rng);
    Vec3 w = lat.perp_widths();

    // Unit normal to the (b, c) face; projecting 'a' onto it gives w.x
    Vec3 bc_cross = lat.b.cross(lat.c);
    Vec3 nx = bc_cross / bc_cross.norm();
    EXPECT_NEAR(std::abs(lat.a.dot(nx)), w.x, 1e-11);

    // Unit normal to the (c, a) face; projecting 'b' onto it gives w.y
    Vec3 ca_cross = lat.c.cross(lat.a);
    Vec3 ny = ca_cross / ca_cross.norm();
    EXPECT_NEAR(std::abs(lat.b.dot(ny)), w.y, 1e-11);

    // Unit normal to the (a, b) face; projecting 'c' onto it gives w.z
    Vec3 ab_cross = lat.a.cross(lat.b);
    Vec3 nz = ab_cross / ab_cross.norm();
    EXPECT_NEAR(std::abs(lat.c.dot(nz)), w.z, 1e-11);
  }
}
