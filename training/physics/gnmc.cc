// Photon transport for the GammaNet training simulator (Geant4).
//
//   gnmc det    <csi|gagg> <side mm> <iso|front> <photons per bin> <seed> <out>   response of the detector
//   gnmc sphere <material> <radius mm>           <photons per bin> <seed> <out>   uniform source in a sphere
//   gnmc shell  <material> <thickness mm>        <photons per bin> <seed> <out>   point source inside a shell
//   gnmc albedo <material>                       <photons per bin> <seed> <out>   reflection on a thick slab
//   gnmc wall   <material> <thickness mm> <iso|normal> <photons per bin> <seed> <out> reflection on a wall, by angle
//   gnmc decay  <material> <Z> <A> <excitation keV> <decays> <seed> <out>         photons and electrons of a nuclide
//   gnmc beta   <window mm> <side mm>            <electrons per bin> <seed> <out> electrons from a point 12 mm away
//   gnmc xray   <material>                       <electrons per bin> <seed> <out> X-rays that electrons make in a heavy sample
//   gnmc shower <material> <MeV>                 <photons> <seed> <out>           photons and electrons of a shower
//   gnmc close  <csi|gagg> <side mm> <Z> <A> <excitation keV> <decays> <seed> <out>  whole decays, 5 mm from the case
//
// Photon energies are in NB bins, evenly spaced in sqrt(E): the width of a scintillator peak is constant there.
// The output is a float32 matrix: probability of each output bin per photon emitted in each input bin.
// "close" gives two spectra per decay instead: photons that arrive together added up, and each one on its own.
// "wall" gives two matrices: the flux at the surface (each photon counts 1/cos of its angle), for a detector beside it, and
// the photons that leave within 30 degrees of the normal per steradian and times 2 pi, for a detector far from it.
// "shower" gives the path in g/cm2 that photons, and then electrons and positrons, travel at each energy in a medium that
// has no end: it is proportional to their flux deep in the atmosphere, where the showers of cosmic rays are in equilibrium.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "G4Box.hh"
#include "G4DecayPhysics.hh"
#include "G4DeexPrecoParameters.hh"
#include "G4Electron.hh"
#include "G4EmCalculator.hh"
#include "G4EmLivermorePhysics.hh"
#include "G4EmParameters.hh"
#include "G4EmPenelopePhysics.hh"
#include "G4EmStandardPhysics_option4.hh"
#include "G4Event.hh"
#include "G4Gamma.hh"
#include "G4GenericIon.hh"
#include "G4HadronicParameters.hh"
#include "G4IonTable.hh"
#include "G4Isotope.hh"
#include "G4LogicalVolume.hh"
#include "G4Material.hh"
#include "G4NistManager.hh"
#include "G4NuclearLevelData.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4PhysicalConstants.hh"
#include "G4RadioactiveDecayPhysics.hh"
#include "G4RunManager.hh"
#include "G4Sphere.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include "G4UserEventAction.hh"
#include "G4UserStackingAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VModularPhysicsList.hh"
#include "G4VProcess.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "Randomize.hh"

static const int NB = 512;
static const double EMIN = 12.0, EMAX = 3100.0;  // keV
static const double X0 = std::sqrt(EMIN), DX = (std::sqrt(EMAX) - std::sqrt(EMIN)) / NB;
static int binOf(double keV) {
  if (keV <= EMIN) return -1;
  int b = int((std::sqrt(keV) - X0) / DX);
  return b < NB ? b : -1;
}

static std::string mode, material;
static double sizeMm = 0, windowMm = 0, showerMeV = 0;
static bool front = false;
static std::vector<double> table;       // [input][output]
static std::vector<double> straight;    // the same, only close to the normal of the wall
static std::vector<double> uncollided;  // [input]
static int inputBin = 0;
static double inputE = 0, deposit = 0, light = 0;
static const int NBETA = 120;
static const double BETA_KEV = 30;  // electron energy bins of the modes "beta" and "xray"
static int decayZ = 0, decayA = 0;
static double decayExc = 0;
// Mode "det": the light of a scintillator is not proportional to the energy of the electrons that make it, so that the
// edges and the valleys of a spectrum are not quite where the energy left in the crystal says, compared with the peaks.
static std::vector<double> lightOf;                     // light of an electron that stops, every LIGHT_KEV
static const double LIGHT_KEV = 0.5;
static const double GAGG_BIRKS = 0.002;                 // cm/MeV: 60 keV give 0.88 of the light per keV of 662, arXiv:2308.06759
static std::vector<double> peakLight, peakCount;        // of the photons that leave all their energy [input]
static std::vector<std::pair<int, float>> partial;      // (input, light) of the others
static double lightAt(double keV) {
  double x = std::min(keV / LIGHT_KEV, double(lightOf.size()) - 1.001);
  int k = int(x);
  return lightOf[k] + (lightOf[k + 1] - lightOf[k]) * (x - k);
}
static bool detector() { return mode == "det" || mode == "beta" || mode == "close"; }
struct Hit { double time = 0, energy = 0; };
static std::map<int, Hit> hits;       // mode "close": energy that each photon of the decay leaves in the crystal
static std::vector<int> ancestor;     // photon of the decay that each track comes from
static double decayTime = -1;
static std::vector<double> together, alone;
static std::vector<double> photonPath, electronPath;  // mode "shower"

static G4Material* mat(const std::string& name) {
  auto* n = G4NistManager::Instance();
  auto fraction = [&](const char* id, double density, std::vector<std::pair<const char*, double>> parts) {
    auto* m = G4Material::GetMaterial(id, false);
    if (m) return m;
    m = new G4Material(id, density * g / cm3, int(parts.size()));
    double total = 0;
    for (auto& p : parts) total += p.second;
    for (auto& p : parts) m->AddElement(n->FindOrBuildElement(p.first), p.second / total);
    return m;
  };
  if (name == "csi") return n->FindOrBuildMaterial("G4_CESIUM_IODIDE");
  if (name == "gagg") return fraction("GAGG", 6.63, {{"Gd", 0.5047}, {"Al", 0.0577}, {"Ga", 0.2237}, {"O", 0.2054}, {"Ce", 0.0085}});
  if (name == "water") return n->FindOrBuildMaterial("G4_WATER");
  if (name == "plastic") return fraction("ABS", 1.05, {{"C", 0.853}, {"H", 0.081}, {"N", 0.066}});
  if (name == "ptfe") return n->FindOrBuildMaterial("G4_TEFLON");
  if (name == "glass") return fraction("GLASS", 2.5, {{"O", 0.46}, {"Si", 0.337}, {"Na", 0.10}, {"Ca", 0.09}, {"K", 0.013}});
  if (name == "soil") return fraction("SOIL", 1.6, {{"O", 0.51}, {"Si", 0.29}, {"Al", 0.08}, {"Fe", 0.05}, {"Ca", 0.03}, {"K", 0.02}, {"H", 0.015}, {"C", 0.015}});
  if (name == "rock") return fraction("ROCK", 2.6, {{"O", 0.49}, {"Si", 0.31}, {"Al", 0.08}, {"Fe", 0.04}, {"Ca", 0.03}, {"K", 0.04}, {"Na", 0.01}});
  if (name == "concrete") return n->FindOrBuildMaterial("G4_CONCRETE");
  if (name == "salt") return fraction("SALT", 1.2, {{"K", 0.5244}, {"Cl", 0.4756}});
  if (name == "al") return n->FindOrBuildMaterial("G4_Al");
  if (name == "fe") return n->FindOrBuildMaterial("G4_Fe");
  if (name == "cu") return n->FindOrBuildMaterial("G4_Cu");
  if (name == "pb") return n->FindOrBuildMaterial("G4_Pb");
  if (name == "w") return n->FindOrBuildMaterial("G4_W");
  if (name == "ore") return fraction("ORE", 4.0, {{"U", 0.35}, {"O", 0.35}, {"Si", 0.18}, {"Fe", 0.06}, {"Ca", 0.06}});
  if (name == "glaze") return fraction("GLAZE", 4.0, {{"Pb", 0.42}, {"U", 0.08}, {"Si", 0.15}, {"Al", 0.03}, {"K", 0.02}, {"O", 0.30}});  // of red ceramics
  if (name == "uo2") return fraction("UO2", 8.0, {{"U", 0.8815}, {"O", 0.1185}});
  if (name == "lyso") return fraction("LYSO", 7.1, {{"Lu", 0.7145}, {"Y", 0.0403}, {"Si", 0.0637}, {"O", 0.1815}});
  if (name == "fr4") return fraction("FR4", 1.95, {{"Si", 0.18}, {"O", 0.35}, {"C", 0.27}, {"H", 0.03}, {"Cu", 0.12}, {"Br", 0.05}});
  if (name == "battery") return fraction("BATTERY", 2.2, {{"C", 0.28}, {"O", 0.20}, {"Co", 0.25}, {"Al", 0.13}, {"Cu", 0.11}, {"H", 0.03}});
  if (name == "air") return n->FindOrBuildMaterial("G4_AIR");
  if (name == "atmosphere") return fraction("ATMOSPHERE", 10.0, {{"N", 0.755}, {"O", 0.232}, {"Ar", 0.013}});  // dense, to fit in the world
  if (name == "vacuum") return n->FindOrBuildMaterial("G4_Galactic");
  std::fprintf(stderr, "unknown material %s\n", name.c_str());
  std::exit(1);
}

static G4LogicalVolume* crystalLV = nullptr;

class Geometry : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    double world = 3 * m;
    auto* lw = new G4LogicalVolume(new G4Box("world", world, world, world), mat("vacuum"), "world");
    auto* pw = new G4PVPlacement(nullptr, {}, lw, "world", nullptr, false, 0);
    auto put = [&](G4VSolid* s, const std::string& m, G4ThreeVector at, G4LogicalVolume* mother, const char* name) {
      auto* l = new G4LogicalVolume(s, mat(m), name);
      new G4PVPlacement(nullptr, at, l, name, mother, false, 0);
      return l;
    };
    if (detector()) {
      // Device: box of plastic with the crystal near one end, the board behind it and the battery further down
      double a = sizeMm / 2 * mm, wall = (mode == "beta" ? windowMm : 1.6) * mm;
      double hx = 17 * mm, hy = 61 * mm, hz = std::max(9 * mm, a + 4.5 * mm + wall - 1.6 * mm);
      auto* outer = put(new G4Box("case", hx, hy, hz), "plastic", {0, -hy + 17 * mm, 0}, lw, "case");
      auto* inner = put(new G4Box("inside", hx - wall, hy - wall, hz - wall), "air", {}, outer, "inside");
      double cy = hy - 17 * mm;
      double front_z = hz - wall - 0.4 * mm;  // the wrapped crystal almost touches the front
      double cz = front_z - 0.6 * mm - a;
      auto* wrap = put(new G4Box("wrap", a + 0.6 * mm, a + 0.6 * mm, a + 0.6 * mm), "ptfe", {0, cy, cz}, inner, "wrap");
      crystalLV = put(new G4Box("crystal", a, a, a), material, {}, wrap, "crystal");
      double pz = cz - a - 0.6 * mm - 0.7 * mm;
      put(new G4Box("board", 13 * mm, 52 * mm, 0.5 * mm), "fr4", {0, 0, pz}, inner, "board");
      put(new G4Box("battery", 13 * mm, 22 * mm, 2.8 * mm), "battery", {0, -28 * mm, pz + 4.5 * mm}, inner, "battery");
      origin = {0, 17 * mm - hy + cy, cz};
      if (mode == "close") put(new G4Sphere("capsule", 0, 3 * mm, 0, twopi, 0, pi), "plastic", {0, origin.y(), hz + 5 * mm}, lw, "capsule");
      capsule = {0, origin.y(), hz + 5 * mm};
    } else if (mode == "sphere") {
      put(new G4Sphere("ball", 0, sizeMm * mm, 0, twopi, 0, pi), material, {}, lw, "ball");
    } else if (mode == "shell") {
      double r = std::max(30.0, sizeMm) * mm;
      put(new G4Sphere("shell", r, r + sizeMm * mm, 0, twopi, 0, pi), material, {}, lw, "shell");
    } else if (mode == "albedo") {
      double t = std::min(1.4 * m, 60 * cm / (mat(material)->GetDensity() / (g / cm3)));
      put(new G4Box("slab", 2.9 * m, 2.9 * m, t / 2), material, {0, 0, -t / 2}, lw, "slab");
    } else if (mode == "wall") {
      put(new G4Box("slab", 1.4 * m, 1.4 * m, sizeMm / 2 * mm), material, {0, 0, -sizeMm / 2 * mm}, lw, "slab");
    } else if (mode == "shower") {
      put(new G4Box("medium", 2.9 * m, 2.9 * m, 2.9 * m), material, {}, lw, "medium");
    } else if (mode == "decay" || mode == "xray") {
      put(new G4Sphere("ball", 0, 1 * m, 0, twopi, 0, pi), material, {}, lw, "ball");
    }
    return pw;
  }
  static G4ThreeVector origin;   // centre of the crystal
  static G4ThreeVector capsule;  // centre of the source in the mode "close"
};
G4ThreeVector Geometry::origin, Geometry::capsule;

class Physics : public G4VModularPhysicsList {
 public:
  Physics() {
    SetVerboseLevel(0);
    if (detector()) RegisterPhysics(new G4EmStandardPhysics_option4(0));
    else if (mode == "xray") RegisterPhysics(new G4EmPenelopePhysics(0));  // with the electrons that ionise the inner shells
    else RegisterPhysics(new G4EmLivermorePhysics(0));
    if (mode == "decay" || mode == "close") {
      RegisterPhysics(new G4DecayPhysics(0));
      RegisterPhysics(new G4RadioactiveDecayPhysics(0));
    }
    auto* p = G4EmParameters::Instance();
    p->SetFluo(true);
    p->SetAuger(false);
    p->SetPixe(false);
    p->SetDeexcitationIgnoreCut(true);
    p->SetLowestElectronEnergy(1 * keV);
    double cut = detector() ? 0.05 * mm : mode == "decay" ? 0.02 * mm : mode == "xray" ? 0.002 * mm : 0.5 * mm;
    SetDefaultCutValue(cut);
  }
};

class Source : public G4VUserPrimaryGeneratorAction {
 public:
  Source() : gun(1) { gun.SetParticleDefinition(mode == "beta" || mode == "xray" ? (G4ParticleDefinition*)G4Electron::Definition() : G4Gamma::Definition()); }
  void GeneratePrimaries(G4Event* ev) override {
    if (mode == "decay" || mode == "close") {
      hits.clear();
      ancestor.assign(2, 0);
      decayTime = -1;
      auto* ion = G4IonTable::GetIonTable()->GetIon(decayZ, decayA, decayExc * keV);
      gun.SetParticleDefinition(ion);
      gun.SetParticleCharge(0);
      gun.SetParticleEnergy(0);
      gun.SetParticlePosition(mode == "close" ? Geometry::capsule : G4ThreeVector());
      gun.SetParticleMomentumDirection({0, 0, 1});
      gun.GeneratePrimaryVertex(ev);
      return;
    }
    double c = 2 * G4UniformRand() - 1, phi = twopi * G4UniformRand(), s = std::sqrt(1 - c * c);
    G4ThreeVector dir(s * std::cos(phi), s * std::sin(phi), c), pos;
    deposit = light = 0;
    if (mode == "beta") {
      inputBin = ev->GetEventID() % NBETA;
      inputE = (inputBin + G4UniformRand()) * BETA_KEV + 1;
      // Isotropic emission from a point 12 mm in front of the case, only towards it
      pos = Geometry::origin + G4ThreeVector(0, 0, sizeMm / 2 * mm + 2.6 * mm + windowMm * mm + 12 * mm);
      dir.setZ(-std::abs(dir.z()));
    } else if (mode == "xray") {
      inputBin = ev->GetEventID() % NBETA;
      inputE = (inputBin + G4UniformRand()) * BETA_KEV + 1;
    } else if (mode == "shower") {
      inputE = showerMeV * 1000;
    } else {
      inputBin = ev->GetEventID() % NB;
      double x = X0 + (inputBin + G4UniformRand()) * DX;
      inputE = x * x;
      if (mode == "det") {
        if (front) {
          double cc = 1 - (1 - std::cos(45 * deg)) * G4UniformRand(), ss = std::sqrt(1 - cc * cc);
          dir.set(ss * std::cos(phi), ss * std::sin(phi), -cc);
        }
        auto e1 = dir.orthogonal().unit(), e2 = dir.cross(e1);
        double r = 20 * mm * std::sqrt(G4UniformRand()), t = twopi * G4UniformRand();
        pos = Geometry::origin - 200 * mm * dir + r * std::cos(t) * e1 + r * std::sin(t) * e2;
      } else if (mode == "sphere") {
        double r = sizeMm * mm * std::cbrt(G4UniformRand()), cc = 2 * G4UniformRand() - 1, t = twopi * G4UniformRand();
        double ss = std::sqrt(1 - cc * cc);
        pos.set(r * ss * std::cos(t), r * ss * std::sin(t), r * cc);
      } else if (mode == "albedo") {
        dir.setZ(-std::abs(dir.z()));  // isotropic source above the surface
        pos.set(0, 0, 1 * um);
      } else if (mode == "wall") {
        if (front) dir.set(0, 0, -1);
        else dir.setZ(-std::abs(dir.z()));
        pos.set(0, 0, 1 * um);
      }
    }
    gun.SetParticleEnergy(inputE * keV);
    gun.SetParticlePosition(pos);
    gun.SetParticleMomentumDirection(dir);
    gun.GeneratePrimaryVertex(ev);
  }
  G4ParticleGun gun;
};

class Stepping : public G4UserSteppingAction {
  // Each electron counts with those that it sets free, whose light is already in lightOf
  static void addLight(const G4Step* step, double deposited) {
    auto* t = step->GetTrack();
    double charge = t->GetDefinition()->GetPDGCharge();
    if (charge == 0) { light += lightAt(deposited); return; }
    if (t->GetCreatorProcess() && t->GetCreatorProcess()->GetProcessName() == "eIoni") return;
    double before = step->GetPreStepPoint()->GetKineticEnergy() / keV, after = step->GetPostStepPoint()->GetKineticEnergy() / keV, lost = before - after;
    if (lost <= 0) return;
    double photons = 0;   // energy that leaves as bremsstrahlung
    for (auto* s : *step->GetSecondaryInCurrentStep())
      if (s->GetDefinition() == G4Gamma::Definition() && s->GetCreatorProcess()->GetProcessName() == "eBrem") photons += s->GetKineticEnergy() / keV;
    light += (lightAt(before) - lightAt(after)) * std::max(0.0, 1 - photons / lost);
  }
 public:
  void UserSteppingAction(const G4Step* step) override {
    if (detector()) {
      if (step->GetPreStepPoint()->GetTouchableHandle()->GetVolume()->GetLogicalVolume() == crystalLV)
{
        double e = step->GetTotalEnergyDeposit() / keV;
        deposit += e;
        if (mode == "det") addLight(step, e);
        if (mode == "close" && e > 0) {
          int id = step->GetTrack()->GetTrackID();
          auto& hit = hits[id < int(ancestor.size()) ? ancestor[id] : 0];
          if (hit.energy == 0) hit.time = step->GetTrack()->GetGlobalTime();
          hit.energy += e;
        }
      }
      return;
    }
    if (mode == "decay" || mode == "xray") return;
    auto* t = step->GetTrack();
    if (mode == "shower") {
      bool photon = t->GetDefinition() == G4Gamma::Definition();
      int b = binOf(step->GetPreStepPoint()->GetKineticEnergy() / keV);
      double path = step->GetStepLength() / cm * mat(material)->GetDensity() / (g / cm3);
      if (b >= 0) (photon ? photonPath : electronPath)[b] += path;
      return;
    }
    auto* next = step->GetPostStepPoint()->GetTouchableHandle()->GetVolume();
    if (mode == "wall") {
      if (step->GetPreStepPoint()->GetPosition().z() < 0 && step->GetPostStepPoint()->GetPosition().z() >= -1 * nm) {
        double c = t->GetMomentumDirection().z();
        int b = binOf(t->GetKineticEnergy() / keV);
        if (t->GetDefinition() == G4Gamma::Definition() && b >= 0 && c > 0) {
          table[size_t(inputBin) * NB + b] += 1 / std::max(c, 0.05);
          if (c > std::cos(30 * deg)) straight[size_t(inputBin) * NB + b] += 1 / (1 - std::cos(30 * deg));
        }
        t->SetTrackStatus(fStopAndKill);
      }
      if (!next) t->SetTrackStatus(fStopAndKill);
      return;
    }
    bool out;
    if (mode == "albedo") out = step->GetPreStepPoint()->GetPosition().z() < 0 && step->GetPostStepPoint()->GetPosition().z() >= 0;
    else {
      double r = step->GetPostStepPoint()->GetPosition().mag();
      double edge = mode == "sphere" ? sizeMm * mm : (std::max(30.0, sizeMm) + sizeMm) * mm;
      out = r >= edge - 1 * nm && step->GetPostStepPoint()->GetStepStatus() == fGeomBoundary;
    }
    if (out) {
      if (t->GetDefinition() == G4Gamma::Definition()) {
        double e = t->GetKineticEnergy() / keV;
        if (t->GetTrackID() == 1 && std::abs(e - inputE) < 1e-6 && mode != "albedo") uncollided[inputBin] += 1;
        else {
          int b = binOf(e);
          if (b >= 0) table[size_t(inputBin) * NB + b] += 1;
        }
      }
      t->SetTrackStatus(fStopAndKill);
    }
    if (!next) t->SetTrackStatus(fStopAndKill);
  }
};

class Events : public G4UserEventAction {
 public:
  void EndOfEventAction(const G4Event*) override {
    if (mode == "close") {
      auto add = [](std::vector<double>& to, double e) { int b = binOf(e); if (b >= 0) to[b] += 1; };
      std::vector<Hit> list;
      for (auto& h : hits) { add(alone, h.second.energy); list.push_back(h.second); }
      while (!list.empty()) {  // isomers can take long to decay: only what arrives within 2 us adds up
        double first = list[0].time, sum = 0;
        for (auto& h : list) first = std::min(first, h.time);
        std::vector<Hit> later;
        for (auto& h : list) { if (h.time < first + 2 * us) sum += h.energy; else later.push_back(h); }
        add(together, sum);
        list.swap(later);
      }
      return;
    }
    if (mode == "det") {
      if (deposit <= 0) return;
      if (std::abs(deposit - inputE) < 0.05) {  // full-energy peak
        uncollided[inputBin] += 1;
        peakLight[inputBin] += light / inputE;
        peakCount[inputBin] += 1;
      } else partial.push_back({inputBin, float(light)});
    } else if (mode == "beta" && deposit > 0) {
      int b = binOf(deposit);
      if (b >= 0) table[size_t(inputBin) * NB + b] += 1;
    }
  }
};

// Mode "decay": every photon and electron is written down when it is born, and photons are not followed
static std::vector<double> gammaLines, xrays, brems, electrons;  // 0.25 keV bins, except electrons: 5 keV
class Stacking : public G4UserStackingAction {
 public:
  G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* t) override {
    if (mode != "decay" && mode != "close" && mode != "xray") return fUrgent;
    auto* d = t->GetDefinition();
    if (t->GetParentID() == 0) return fUrgent;
    if (mode == "xray") {
      if (d != G4Gamma::Definition()) return t->GetKineticEnergy() < 60 * keV ? fKill : fUrgent;  // too little for a K shell
      int b = binOf(t->GetKineticEnergy() / keV);
      if (b >= 0 && t->GetCreatorProcess()->GetProcessName() == "eIoni") table[size_t(inputBin) * NB + b] += 1;
      return fKill;
    }
    if (mode == "close") return close(t);
    double e = t->GetKineticEnergy() / keV;
    auto* p = t->GetCreatorProcess();
    std::string name = p ? p->GetProcessName() : "";
    bool fromDecay = name.find("adioactiv") != std::string::npos;
    if (d == G4Gamma::Definition()) {
      size_t i = size_t(e / 0.25);
      if (i < gammaLines.size()) (fromDecay ? (t->GetCreatorModelName().find("Atom") != std::string::npos ? xrays : gammaLines) : name == "eBrem" ? brems : name == "annihil" ? gammaLines : xrays)[i] += 1;
      return fKill;
    }
    if (d == G4Electron::Definition()) {
      if (fromDecay) {
        size_t i = size_t(e / 5);
        if (i < electrons.size()) electrons[i] += 1;
      }
      return e < 15 ? fKill : fUrgent;
    }
    if (d->GetPDGCharge() == 0 && d->GetPDGMass() < 1 * MeV && d->GetParticleName() != "gamma") return fKill;  // neutrinos
    if (d->GetParticleName() == "alpha") return fKill;
    if (d->GetParticleType() == "nucleus") {
      // Follow only isomers of the same nuclide: other daughters are simulated apart
      return d->GetAtomicMass() == decayA && d->GetPDGLifeTime() < 0 ? fKill : (isomer(t) ? fUrgent : fKill);
    }
    return fUrgent;
  }
  // Photons of the decay and of the annihilation are followed; electrons of the decay stay in the capsule
  static G4ClassificationOfNewTrack close(const G4Track* t) {
    auto* d = t->GetDefinition();
    auto* p = t->GetCreatorProcess();
    std::string name = p ? p->GetProcessName() : "";
    bool fromDecay = name.find("adioactiv") != std::string::npos;
    size_t id = t->GetTrackID();
    if (ancestor.size() <= id) ancestor.resize(id + 1, 0);
    bool own = fromDecay || name == "annihil";
    ancestor[id] = own ? int(id) : ancestor[t->GetParentID()];
    if (d->GetParticleType() == "nucleus") {
      if (d->GetParticleName() == "alpha" || !isomer(t)) return fKill;
    } else if (d != G4Gamma::Definition() && d->GetPDGCharge() == 0) return fKill;
    if (fromDecay) {
      if (d == G4Electron::Definition()) return fKill;
      // The time counts from the first decay, which happens after up to billions of years
      if (decayTime < 0) decayTime = t->GetGlobalTime();
      if (t->GetParentID() == 1) const_cast<G4Track*>(t)->SetGlobalTime(std::max(0.0, t->GetGlobalTime() - decayTime));
    }
    return fUrgent;
  }
  static bool isomer(const G4Track* t) {
    auto* ion = dynamic_cast<const G4Ions*>(t->GetDefinition());
    return ion && ion->GetExcitationEnergy() > 0;  // Ba-137m after Cs-137, Tc-99m is excluded by its long half-life
  }
};

// Light of an electron that stops in the crystal, from the light per keV at each density of ionisation
static void electronLight() {
  G4EmCalculator calculator;
  auto* crystal = mat(material);
  lightOf.assign(size_t(4000 / LIGHT_KEV), 0);
  for (size_t k = 1; k < lightOf.size(); ++k) {
    double dedx = calculator.ComputeElectronicDEDX(std::max(1.0, (k - 0.5) * LIGHT_KEV) * keV, G4Electron::Definition(), crystal) / (MeV / cm);
    double yield;
    if (material == "csi") {  // CsI(Tl), arXiv:2207.06696: pairs that do not recombine and quenching
      const double pairs = 0.326, onsager = 34.1, halo = 0.121, birks = 1338;
      yield = (1 - pairs * std::exp(-dedx / onsager)) * ((1 - halo) / (1 + (1 - halo) * dedx / birks) + halo);
    } else yield = 1 / (1 + GAGG_BIRKS * dedx);
    lightOf[k] = lightOf[k - 1] + yield * LIGHT_KEV;
  }
}

// The scale of the device puts the peaks at their energies: the same light is the same energy for the other pulses
static void onScaleOfPeaks() {
  std::vector<double> perKeV(NB), scale(NB);
  for (int i = 0; i < NB; ++i) {  // smooth, except across the K edges, at 33 to 50 keV
    double sum = 0, n = 0;
    for (int j = std::max(0, i - 4); j <= std::min(NB - 1, i + 4); ++j) {
      double a = X0 + (i + 0.5) * DX, b = X0 + (j + 0.5) * DX;
      if (std::max(a, b) < std::sqrt(55.0) && i != j) continue;
      sum += peakLight[j]; n += peakCount[j];
    }
    perKeV[i] = n > 0 ? sum / n : perKeV[std::max(0, i - 1)];
  }
  for (int i = 0; i < NB; ++i) {
    double e = X0 + (i + 0.5) * DX;
    scale[i] = std::max(e * e * perKeV[i], i ? scale[i - 1] : 0.0);
  }
  for (auto& p : partial) {
    double e;
    int k = int(std::lower_bound(scale.begin(), scale.end(), double(p.second)) - scale.begin());
    if (k == 0) e = p.second / perKeV[0];
    else if (k == NB) continue;
    else {
      double f = (p.second - scale[k - 1]) / std::max(scale[k] - scale[k - 1], 1e-9), x = X0 + (k - 0.5 + f) * DX;
      e = x * x;
    }
    int b = binOf(e);
    if (b >= 0) table[size_t(p.first) * NB + b] += 1;
  }
}

int main(int argc, char** argv) {
  if (argc < 5) return 1;
  mode = argv[1];
  long n = 0, seed = 0;
  std::string out;
  int i = 2;
  if (mode == "det") { material = argv[i++]; sizeMm = atof(argv[i++]); front = std::string(argv[i++]) == "front"; }
  else if (mode == "sphere" || mode == "shell") { material = argv[i++]; sizeMm = atof(argv[i++]); }
  else if (mode == "wall") { material = argv[i++]; sizeMm = atof(argv[i++]); front = std::string(argv[i++]) == "normal"; }
  else if (mode == "albedo" || mode == "xray") material = argv[i++];
  else if (mode == "shower") { material = argv[i++]; showerMeV = atof(argv[i++]); }
  else if (mode == "decay") { material = argv[i++]; decayZ = atoi(argv[i++]); decayA = atoi(argv[i++]); decayExc = atof(argv[i++]); }
  else if (mode == "close") {
    material = argv[i++]; sizeMm = atof(argv[i++]); decayZ = atoi(argv[i++]); decayA = atoi(argv[i++]); decayExc = atof(argv[i++]);
  } else if (mode == "beta") {
    material = "csi"; windowMm = atof(argv[i++]); sizeMm = atof(argv[i++]);
  }
  n = atol(argv[i++]); seed = atol(argv[i++]); out = argv[i++];
  CLHEP::HepRandom::setTheSeed(seed);
  table.assign(size_t(NB) * NB, 0);
  if (mode == "wall") straight = table;
  uncollided.assign(NB, 0);
  together.assign(NB, 0); alone.assign(NB, 0); photonPath.assign(NB, 0); electronPath.assign(NB, 0);
  gammaLines.assign(16000, 0); xrays = brems = gammaLines; electrons.assign(1000, 0);

  auto* rm = new G4RunManager;
  rm->SetVerboseLevel(0);
  rm->SetUserInitialization(new Geometry);
  if (mode == "decay" || mode == "close") {
    auto* par = G4NuclearLevelData::GetInstance()->GetParameters();
    par->SetStoreICLevelData(true);
    par->SetInternalConversionFlag(true);
    par->SetMaxLifeTime(1000 * second);
    G4HadronicParameters::Instance()->SetTimeThresholdForRadioactiveDecay(1e30 * year);
  }
  rm->SetUserInitialization(new Physics);
  rm->SetUserAction(new Source);
  rm->SetUserAction(new Stepping);
  rm->SetUserAction(new Events);
  rm->SetUserAction(new Stacking);
  rm->Initialize();
  if (mode == "det") {
    rm->BeamOn(0);  // builds the tables that the stopping power needs
    peakLight.assign(NB, 0); peakCount.assign(NB, 0);
    electronLight();
  }
  long events = mode == "decay" || mode == "close" || mode == "shower" ? n : mode == "beta" || mode == "xray" ? n * NBETA : n * NB;
  rm->BeamOn(int(events));

  if (mode == "det") onScaleOfPeaks();
  FILE* f = std::fopen(out.c_str(), "wb");
  auto put = [&](const std::vector<double>& v, double norm) {
    std::vector<float> w(v.size());
    for (size_t k = 0; k < v.size(); ++k) w[k] = float(v[k] / norm);
    std::fwrite(w.data(), 4, w.size(), f);
  };
  if (mode == "decay") { put(gammaLines, n); put(xrays, n); put(brems, n); put(electrons, n); }
  else if (mode == "close") { put(together, n); put(alone, n); }
  else if (mode == "shower") { put(photonPath, n); put(electronPath, n); }
  else if (mode == "beta" || mode == "xray") { table.resize(size_t(NBETA) * NB); put(table, n); }
  else if (mode == "wall") { put(table, n); put(straight, n); }
  else { put(uncollided, n); put(table, n); }
  std::fclose(f);
  delete rm;
  return 0;
}
