// Dose behind a shield, for the page "Shielding and dose" (Geant4).
//
//   shield <material> <photons per energy> <seed> <out.json>
//
// A point source is in the centre of a ball of the material. For each energy, the balls have the radii MFP, in mean free
// paths, and each one is seen alone: a photon counts the first time that it, or the one that it comes from, gets to the
// radius, because out of there it would not come back. One run gives them all. The far dose is proportional to the sum of
// H*(10)/fluence of the photons that come out, scattered ones and X-rays of the shield included. Those that have not touched
// anything are not simulated, because it is known how many there are.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "G4EmCalculator.hh"
#include "G4EmLivermorePhysics.hh"
#include "G4EmParameters.hh"
#include "G4Event.hh"
#include "G4Gamma.hh"
#include "G4LogicalVolume.hh"
#include "G4Material.hh"
#include "G4NistManager.hh"
#include "G4Orb.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4PhysicalConstants.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include "G4UserEventAction.hh"
#include "G4UserStackingAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VModularPhysicsList.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "Randomize.hh"

static const std::vector<double> MFP = {0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10};
static std::vector<double> energies = {15, 20, 30, 40, 50, 60, 80, 100, 125, 150, 200, 300, 400, 500, 662, 800, 1000, 1250, 1500, 2000, 2614, 3100};
static double energy = 0, path = 0;   // keV and mm
static std::vector<double> sum(MFP.size()), squares(MFP.size());
static std::vector<double> own(MFP.size());      // of the photon that is being followed
static std::vector<size_t> passed;               // radii that each track and those before it have crossed

// H*(10) per fluence, pSv cm2 (ICRP 74, table A.21), interpolated in the logarithms
static double dose(double keV) {
  static const std::vector<std::pair<double, double>> H = {
      {10, 0.061}, {15, 0.83}, {20, 1.05}, {30, 0.81}, {40, 0.64}, {50, 0.55}, {60, 0.51}, {80, 0.53}, {100, 0.61}, {150, 0.89},
      {200, 1.20}, {300, 1.80}, {400, 2.38}, {500, 2.93}, {600, 3.44}, {800, 4.38}, {1000, 5.20}, {1500, 6.90}, {2000, 8.60}, {3000, 11.1}, {4000, 13.4}};
  if (keV < H[0].first) return 0;
  size_t i = 1;
  while (i + 1 < H.size() && H[i].first < keV) ++i;
  double f = std::log(keV / H[i - 1].first) / std::log(H[i].first / H[i - 1].first);
  return H[i - 1].second * std::pow(H[i].second / H[i - 1].second, f);
}

static G4Material* mat(const std::string& name) {
  auto* n = G4NistManager::Instance();
  auto* m = n->FindOrBuildMaterial("G4_" + name);
  if (!m) { std::fprintf(stderr, "unknown material %s\n", name.c_str()); std::exit(1); }
  return m;
}

static std::string material;
class Ball : public G4VUserDetectorConstruction {
  G4VPhysicalVolume* Construct() override {   // so large that nothing gets to its end
    auto* l = new G4LogicalVolume(new G4Orb("ball", 100 * km), mat(material), "ball");
    return new G4PVPlacement(nullptr, {}, l, "ball", nullptr, false, 0);
  }
};

class Physics : public G4VModularPhysicsList {
 public:
  Physics() {
    SetVerboseLevel(0);
    RegisterPhysics(new G4EmLivermorePhysics(0));
    auto* p = G4EmParameters::Instance();
    p->SetFluo(true);
    p->SetDeexcitationIgnoreCut(true);
    SetDefaultCutValue(0.05 * mm);
  }
  void SetCuts() override {   // the electrons set free by others only take time
    SetCutsWithDefault();
    SetCutValue(5 * mm, "e-");
  }
};

class Source : public G4VUserPrimaryGeneratorAction {
 public:
  Source() : gun(1) { gun.SetParticleDefinition(G4Gamma::Definition()); }
  void GeneratePrimaries(G4Event* ev) override {
    passed.assign(2, 0);
    std::fill(own.begin(), own.end(), 0.0);
    gun.SetParticleEnergy(energy * keV);
    gun.SetParticleMomentumDirection({0, 0, 1});
    gun.GeneratePrimaryVertex(ev);
  }
  G4ParticleGun gun;
};

class Stepping : public G4UserSteppingAction {
  void UserSteppingAction(const G4Step* step) override {
    auto* t = step->GetTrack();
    size_t id = t->GetTrackID();
    if (passed.size() <= id) passed.resize(id + 1, 0);
    auto* before = step->GetPreStepPoint();
    double r = step->GetPostStepPoint()->GetPosition().mag();   // the farthest point of a straight step from the centre
    bool direct = id == 1 && before->GetMomentumDirection().z() == 1 && before->GetKineticEnergy() == energy * keV;
    bool photon = t->GetDefinition() == G4Gamma::Definition();
    size_t& k = passed[id];
    while (k < MFP.size() && r >= MFP[k] * path) {
      if (photon && !direct) own[k] += dose(before->GetKineticEnergy() / keV);
      ++k;
    }
    if (k == MFP.size() || (photon && t->GetKineticEnergy() < 10 * keV)) t->SetTrackStatus(fStopAndKill);
    for (auto* s : *step->GetSecondaryInCurrentStep()) const_cast<G4Track*>(s)->SetWeight(1.0 + k);  // it goes with them
  }
};

class Stacking : public G4UserStackingAction {
  G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* t) override {
    size_t id = t->GetTrackID();
    if (passed.size() <= id) passed.resize(id + 1, 0);
    if (t->GetParentID() > 0) passed[id] = size_t(t->GetWeight() + 0.5) - 1;
    return t->GetKineticEnergy() < 10 * keV ? fKill : fUrgent;
  }
};

class Events : public G4UserEventAction {
  void EndOfEventAction(const G4Event*) override {
    for (size_t k = 0; k < MFP.size(); ++k) { sum[k] += own[k]; squares[k] += own[k] * own[k]; }
  }
};

int main(int argc, char** argv) {
  if (argc < 5) return 1;
  material = argv[1];
  long n = atol(argv[2]);
  CLHEP::HepRandom::setTheSeed(atol(argv[3]));
  if (material == "Pb") energies.insert(energies.end(), {87.9, 88.1, 91, 95, 110});
  if (material == "W") energies.insert(energies.end(), {69.4, 69.6, 72, 76, 90});
  auto* rm = new G4RunManager;
  rm->SetVerboseLevel(0);
  rm->SetUserInitialization(new Ball);
  rm->SetUserInitialization(new Physics);
  rm->SetUserAction(new Source);
  rm->SetUserAction(new Stepping);
  rm->SetUserAction(new Stacking);
  rm->SetUserAction(new Events);
  rm->Initialize();
  energy = 1000;
  path = 1;
  rm->BeamOn(1);   // builds the tables of the calculator
  G4EmCalculator calculator;
  auto mu = [&](double e) {
    double total = 0;
    for (auto* p : {"phot", "compt", "conv", "Rayl"}) total += calculator.ComputeCrossSectionPerVolume(e * keV, G4Gamma::Definition(), p, mat(material));
    return total;   // 1/mm
  };
  FILE* f = std::fopen(argv[4], "w");
  std::fprintf(f, "{\"density\": %.5g, \"mu\": [", mat(material)->GetDensity() / (g / cm3));
  for (int i = 0; i <= 600; ++i) {
    double e = 15 * std::pow(3200.0 / 15, i / 600.0);
    std::fprintf(f, "%s[%.5g, %.5g]", i ? ", " : "", e, mu(e) * cm);
  }
  std::fprintf(f, "], \"runs\": [");
  for (size_t i = 0; i < energies.size(); ++i) {
    energy = energies[i];
    path = 1 / mu(energy);
    std::fill(sum.begin(), sum.end(), 0.0);
    std::fill(squares.begin(), squares.end(), 0.0);
    rm->BeamOn(int(n));
    std::fprintf(f, "%s{\"energy\": %g, \"mu\": %.6g, \"buildup\": [", i ? ", " : "", energy, mu(energy) * cm);
    for (size_t k = 0; k < MFP.size(); ++k) {
      double norm = dose(energy) * std::exp(-MFP[k]), mean = sum[k] / n;
      std::fprintf(f, "%s[%g, %.5g, %.2g]", k ? ", " : "", MFP[k], 1 + mean / norm, std::sqrt(std::max(0.0, squares[k] / n - mean * mean) / n) / norm);
    }
    std::fprintf(f, "]}");
    std::fflush(f);
  }
  std::fprintf(f, "]}\n");
  std::fclose(f);
  delete rm;
  return 0;
}
