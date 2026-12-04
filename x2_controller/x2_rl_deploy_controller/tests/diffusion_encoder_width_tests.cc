// The loaded VAE contract declares the encoder reference width, and the encoder graph must
// declare the same one.  This file proves both halves without a trained artifact:
//
//   - a version-1 contract (reference_dim 68) and a version-2 contract (reference_dim 130, one
//     `motion_lookahead` field appended) both parse, and the parsed width is the width the
//     contract declares -- no constant decides it;
//   - a contract whose declared widths disagree with each other is refused;
//   - an encoder graph is accepted only for the width it declares, at 68 and at 130.
//
// WHAT IS SYNTHETIC
//   - the contracts are derived from the structural bundle fixture's `valid/vae_contract.json`,
//     which tools/diffusion_d5/make_bundle_fixture.py writes; the 130-wide case is that document
//     with one appended field, a widened encoder shape, a widened normalizer and schema_version 2;
//   - the graphs are zero-weight `MatMul(reference[1,width] -> latent[1,32])` stand-ins written by
//     tools/diffusion_d5/make_encoder_fixture.py.  They have no trained weights; only the declared
//     input width is meaningful here.
//   A real version-2 bundle needs the exporter, which was not part of this change.
//
// usage: x2_diffusion_encoder_width_tests <graph_fixture_dir> <bundle_fixture_valid_dir>
//
// Exit code: the number of failed checks.

#include <yaml-cpp/yaml.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "x2_rl_deploy_controller/diffusion_numerics.h"
#include "x2_rl_deploy_controller/vae_tracking_adapter.h"
#include "test_support.h"

using x2_test::checks;
using x2_test::failures;

namespace fs = std::filesystem;
namespace {

constexpr int kVersionOneReferenceDim = 68;
constexpr int kVersionTwoReferenceDim = 130;
constexpr int kLookaheadDim = kVersionTwoReferenceDim - kVersionOneReferenceDim;

std::string ReadFile(const fs::path &path)
{
  std::ifstream input(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
}

/// The fixture contract, optionally widened to the version-2 reference layout.  The widening is the
/// only difference between the two documents; every other field stays the fixture's own.
YAML::Node FixtureContract(const fs::path &contract_path, bool version_two)
{
  YAML::Node document = YAML::LoadFile(contract_path.string());
  if (!version_two) return document;
  document["schema"]["schema_version"] = 2;
  document["schema"]["reference_dim"] = kVersionTwoReferenceDim;
  // A version-2 reference carries the future joint target, so the contract must state how far
  // ahead it reaches.  The training cohort used 0.2 s; the value is contract data, not a constant.
  document["schema"]["lookahead_s"] = 0.2;
  document["interfaces"]["encoder"]["inputs"]["reference"][1] = kVersionTwoReferenceDim;
  document["normalizers"]["reference"]["dimension"] = kVersionTwoReferenceDim;
  for (int index = 0; index < kLookaheadDim; ++index) {
    document["normalizers"]["reference"]["mean"].push_back(0.0);
    document["normalizers"]["reference"]["m2"].push_back(0.0);
  }
  YAML::Node lookahead;
  lookahead["name"] = "motion_lookahead";
  lookahead["dimension"] = kLookaheadDim;
  lookahead["frame"]["name"] = "reference";
  lookahead["frame"]["verification"] = "declared_unverified";
  document["schema"]["reference_fields"].push_back(lookahead);
  return document;
}

bool Parses(const YAML::Node &document, VaeDeploymentContract *contract, std::string *error)
{
  error->clear();
  return ParseVaeDeploymentContract(YAML::Dump(document), contract, error);
}

}  // namespace

int main(int argc, char **argv)
{
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <graph_fixture_dir> <bundle_fixture_valid_dir>\n", argv[0]);
    return 1;
  }
  const fs::path graphs(argv[1]);
  const fs::path contract_path = fs::path(argv[2]) / "vae_contract.json";
  if (!fs::exists(contract_path)) {
    std::fprintf(stderr, "FAIL missing fixture contract %s\n", contract_path.c_str());
    return 1;
  }

  // The version-1 contract keeps its declared width.
  VaeDeploymentContract version_one;
  std::string error;
  CHECK(Parses(FixtureContract(contract_path, false), &version_one, &error));
  CHECK(version_one.reference_dim == kVersionOneReferenceDim);

  // The version-2 contract declares 130 and parses to 130.
  VaeDeploymentContract version_two;
  CHECK(Parses(FixtureContract(contract_path, true), &version_two, &error));
  CHECK(version_two.reference_dim == kVersionTwoReferenceDim);
  CHECK(version_two.conditioning_dim == version_one.conditioning_dim);

  // The declared schema version is not a gate: the same widths under another declared version parse.
  YAML::Node other_version = FixtureContract(contract_path, true);
  other_version["schema"]["schema_version"] = 7;
  VaeDeploymentContract unversioned;
  CHECK(Parses(other_version, &unversioned, &error));
  CHECK(unversioned.reference_dim == kVersionTwoReferenceDim);

  // Declared widths that disagree with each other are refused.
  YAML::Node narrow_interface = FixtureContract(contract_path, true);
  narrow_interface["interfaces"]["encoder"]["inputs"]["reference"][1] = kVersionOneReferenceDim;
  VaeDeploymentContract refused;
  CHECK(!Parses(narrow_interface, &refused, &error));
  CHECK(error.find("disagree") != std::string::npos);

  YAML::Node narrow_normalizer = FixtureContract(contract_path, true);
  narrow_normalizer["normalizers"]["reference"]["dimension"] = kVersionOneReferenceDim;
  CHECK(!Parses(narrow_normalizer, &refused, &error));

  // The reference field list follows the declared width: 130 without `motion_lookahead` is refused,
  // and so is a 130-wide `motion_lookahead` under a 68-wide declaration.
  YAML::Node missing_lookahead = FixtureContract(contract_path, true);
  missing_lookahead["schema"]["reference_fields"].remove(3);
  CHECK(!Parses(missing_lookahead, &refused, &error));
  YAML::Node narrow_fields = FixtureContract(contract_path, false);
  narrow_fields["schema"]["reference_fields"].push_back(FixtureContract(contract_path, true)
                                                            ["schema"]["reference_fields"][3]);
  CHECK(!Parses(narrow_fields, &refused, &error));

  // The graphs.  The 130-wide graph is the new case: it loads for the 130-wide contract and for no
  // other width, and the 68-wide graph is refused for the 130-wide contract.
  const std::string graph_68 = ReadFile(graphs / "synthetic_encoder_68.onnx");
  const std::string graph_130 = ReadFile(graphs / "synthetic_encoder_130.onnx");
  const std::vector<unsigned char> bytes_68(graph_68.begin(), graph_68.end());
  const std::vector<unsigned char> bytes_130(graph_130.begin(), graph_130.end());
  CHECK(!bytes_68.empty() && !bytes_130.empty());

  std::unique_ptr<x2::d5::BootstrapEncoderModel> encoder_68 =
      x2::d5::BootstrapEncoderModel::CreateFromBytes(bytes_68, version_one.reference_dim, &error);
  CHECK(encoder_68 != nullptr);
  std::unique_ptr<x2::d5::BootstrapEncoderModel> encoder_130 =
      x2::d5::BootstrapEncoderModel::CreateFromBytes(bytes_130, version_two.reference_dim, &error);
  CHECK(encoder_130 != nullptr);

  CHECK(x2::d5::BootstrapEncoderModel::CreateFromBytes(bytes_130, version_one.reference_dim, &error) == nullptr);
  CHECK(x2::d5::BootstrapEncoderModel::CreateFromBytes(bytes_68, version_two.reference_dim, &error) == nullptr);

  // Both accepted pairs encode, so the graph really received the declared width.
  x2::d5::BootstrapEncoderInput reference{};
  x2::d5::RawLatent latent{};
  if (encoder_68 != nullptr) {
    reference.fill(0.0F);
    CHECK(encoder_68->Encode(reference, static_cast<std::size_t>(version_one.reference_dim), &latent, &error));
    CHECK(std::isfinite(latent[0]));
    CHECK(!encoder_68->Encode(reference, static_cast<std::size_t>(version_two.reference_dim), &latent, &error));
  }
  if (encoder_130 != nullptr) {
    reference.fill(0.5F);
    CHECK(encoder_130->Encode(reference, static_cast<std::size_t>(version_two.reference_dim), &latent, &error));
    CHECK(std::isfinite(latent[0]));
  }

  std::printf("encoder width checks: %d executed, %d failed\n", checks, failures);
  return failures;
}
