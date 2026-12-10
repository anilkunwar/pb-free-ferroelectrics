#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Pb-Free Ferroelectric Domain Switching & Energy Storage Ontology v1.0
======================================================================
Refactored from the Li-metal battery dendrite-growth ontology to support
lead-free perovskite ferroelectrics (BNT, BT, KNN, BFO, SBN-based systems).

PHYSICS SHIFTS vs. Battery Version
----------------------------------
  * Electrochemical deposition   ->  Electromechanical coupling
  * Butler-Volmer kinetics       ->  Landau-Khalatnikov dynamics
  * Chemical free energy         ->  Landau-Devonshire free energy
  * Ionic concentration          ->  Space charge / oxygen vacancies
  * Overpotential                ->  Local electric field
  * Dendrite growth              ->  Polarization switching / domain evolution
  * Dead lithium                 ->  Fatigue imprint / electrical treeing
  * Solid-liquid ratio (S/L)     ->  Grain / grain-boundary fraction
  * LLZO / LiPF6 / Li metal      ->  BNT / BT / KNN / BFO / SrTiO3 / SBN

This module is a DROP-IN REPLACEMENT for the battery-specific ontology
section (BatteryProblem, BatteryProblemDefinition, DENDRITE_*,
NUMERICAL_MODELS_PHYSICS, FOUR_CATEGORIES, EXPERT_CATEGORY,
_HIERARCHY_PARENTS, etc.) in the parent Streamlit application.

All battery-only concepts, materials, patterns, and problem definitions
have been removed; the ferroelectric analogues use the SAME architectural
shape (enum + dataclass + concept-node graph + 32-expert LatentMoE list +
5 QDWA categories + hierarchy parents dict) so the downstream graph
builder, GNN, LatentMoE, QDWA, and VLM components work unchanged.

Sections in this file
---------------------
  1. Enums           (FerroProblem, ConceptType, RelationshipType)
  2. Problem def     (FerroelectricProblemDefinition dataclass)
  3. Concept graph   (ConceptNode, FerroelectricOntology class)
  4. Expert labels   (FERRO_EXPERT_LABELS — 32 experts)
  5. Pb-free comps   (FERROELECTRIC_COMPOSITIONS — replaces NUMERICAL_MODELS_PHYSICS)
  6. Problem cards   (FERROELECTRIC_RESEARCH_PROBLEMS dict)
  7. QDWA categories (FERRO_CATEGORIES, CATEGORY_SEEDS, EXPERT_CATEGORY)
  8. Hierarchy       (FERRO_HIERARCHY_PARENTS)
  9. NLP patterns    (keywords, quantitative patterns, regex categories)
 10. Helpers         (concept extraction, normalization, categorization)

Author : Pb-Free Ferroelectric Working Group
Date   : 2026-12-11
"""

import re
from enum import Enum
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any, Set, Iterable

# ============================================================================
# 1. ENUMS AND CATEGORIES
# ============================================================================
class FerroProblem(Enum):
    """Research sub-problems for Pb-free ferroelectrics.

    Replaces the original BatteryProblem enum.  Each value drives a separate
    problem-definition card and a separate QDWA weighting bucket.
    """
    DOMAIN_SWITCHING        = "domain_switching"            # MPB, electrostrain, polarization reversal
    RELAXOR_ENERGY_STORAGE  = "relaxor_energy_storage"      # Wrec, eta, PNRs, slim P-E loops
    BREAKDOWN_AND_FATIGUE   = "breakdown_and_fatigue"       # Eb, oxygen vacancies, fatigue imprint
    MPB_ENGINEERING         = "mpb_engineering"             # Composition tuning near MPB / PPT
    DEFECT_CHEMISTRY        = "defect_chemistry"            # Doping, vacancy control, defect dipoles
    GENERAL                 = "general"
    MULTI_PROBLEM           = "multi_problem"


class ConceptType(Enum):
    """Concept categories.

    Same vocabulary as the dendrite version (MATERIAL, PROCESS, PROPERTY,
    PHENOMENON, METHOD, PARAMETER, MICROSTRUCTURE, GENERAL) plus two
    new ones specific to ferroelectrics:
      * PHASE_STRUCTURE  — crystallographic phases (R3c, P4bm, P4mm, Pm-3m)
      * DEFECT           — point defects (oxygen vacancy, defect dipole)
    """
    MATERIAL         = "material"
    PROCESS          = "process"
    PROPERTY         = "property"
    PHENOMENON       = "phenomenon"
    METHOD           = "method"
    PARAMETER        = "parameter"
    MICROSTRUCTURE   = "microstructure"
    PHASE_STRUCTURE  = "phase_structure"   # NEW
    DEFECT           = "defect"            # NEW
    GENERAL          = "general"


class RelationshipType(Enum):
    """Relationship vocabulary.

    Inherits all types from the dendrite ontology (CAUSES, DRIVES,
    SUPPRESSES, CONSTRAINS, DETERMINES, ENABLES, FORMS, STABILIZES, ...)
    plus one new ferroelectric-specific verb:
      * PINNS  — defect dipole pins domain wall / polarization
    """
    SYNONYM       = "synonym"
    HYPERNYM      = "hypernym"
    HYPONYM       = "hyponym"
    CAUSES        = "causes"
    RESULTS_IN    = "results_in"
    INFLUENCES    = "influences"
    DEPENDS_ON    = "depends_on"
    PART_OF       = "part_of"
    HAS_PART      = "has_part"
    CO_OCCURS     = "co_occurs"
    SEMANTIC      = "semantic"
    INFERRED      = "inferred"
    BRIDGE        = "bridge"
    CONSTRAINS    = "constrains"
    MODIFIES      = "modifies"
    DETERMINES    = "determines"
    SUPPRESSES    = "suppresses"
    CORRECTS      = "corrects"
    SELECTS       = "selects"
    INITIATES     = "initiates"
    DRIVES        = "drives"
    TRANSITIONS_TO = "transitions_to"     # NEW: R3c -> P4bm phase transitions
    REPLACES      = "replaces"
    FORMS         = "forms"
    PROCESSES     = "processes"
    STABILIZES    = "stabilizes"
    PRESERVES     = "preserves"
    GENERATES     = "generates"
    ENABLES       = "enables"
    PINNS         = "pinns"               # NEW: defect-dipole pinning
    DISCOVERS     = "discovers"
    BOUNDS        = "bounds"
    QUANTIFIES    = "quantifies"
    EVALUATES     = "evaluates"
    COMPARES      = "compares"
    COMPUTES      = "computes"
    MODELS        = "models"
    AVERAGES      = "averages"
    MAPS          = "maps"
    SIMULATES     = "simulates"
    DETECTS       = "detects"
    INTEGRATES    = "integrates"
    COUPLES       = "couples"
    CHARACTERIZES = "characterizes"
    DECOMPOSES    = "decomposes"
    CORRELATES    = "correlates"
    STRENGTHENS   = "strengthens"
    EXPLAINS      = "explains"
    INTERPRETS    = "interprets"
    GROUPS        = "groups"
    VISUALIZES    = "visualizes"
    CONSTRUCTS    = "constructs"
    ACCELERATES   = "accelerates"
    ENFORCES      = "enforces"
    GENERAL       = "general"


# ============================================================================
# 2. PROBLEM DEFINITION DATA STRUCTURE
# ============================================================================
@dataclass
class FerroelectricProblemDefinition:
    """Replaces BatteryProblemDefinition.

    Field set matches the original so the FallbackAnalyzer, QDWA weight
    allocator, and visualization panels need no changes.
    """
    problem_id: FerroProblem
    title: str
    scientific_description: str
    root_cause: str
    key_concepts: List[str]
    key_relationships: List[Tuple[str, str, str]]   # (source, rel_type_name, target)
    solution_directions: List[str]
    relevant_descriptors: List[str]
    relevant_phenomena: List[str]
    relevant_properties: List[str]
    example_queries: List[str]
    visualization_focus: List[str]

    def get_ontology_concepts(self) -> Set[str]:
        """Flatten every concept referenced by this problem card."""
        concepts: Set[str] = set(
            self.key_concepts
            + self.relevant_descriptors
            + self.relevant_phenomena
            + self.relevant_properties
        )
        for src, _rel, tgt in self.key_relationships:
            concepts.update([src, tgt])
        return concepts


# ============================================================================
# 3. CONCEPT NODE + ONTOLOGY GRAPH
# ============================================================================
@dataclass
class ConceptNode:
    """A single concept in the ferroelectric ontology.

    Same shape as the dendrite-version ConceptNode so the
    AdvancedConceptResolver and EnhancedConceptExtractor work unchanged.
    """
    canonical_name: str
    concept_type: ConceptType
    synonyms: Set[str] = field(default_factory=set)
    hypernyms: Set[str] = field(default_factory=set)
    hyponyms: Set[str] = field(default_factory=set)
    related_processes: Set[str] = field(default_factory=set)
    related_properties: Set[str] = field(default_factory=set)
    definition: str = ""

    def add_synonym(self, synonym: str) -> None:
        self.synonyms.add(synonym.lower().strip())

    def is_match(self, text: str) -> bool:
        text_lower = text.lower().strip()
        if text_lower == self.canonical_name.lower():
            return True
        return text_lower in self.synonyms


@dataclass
class Relationship:
    source: str
    target: str
    rel_type: RelationshipType
    confidence: float = 1.0
    evidence: str = ""
    inferred: bool = False


class FerroelectricOntology:
    """Comprehensive ontology for Pb-free ferroelectric domain switching
    and energy storage.

    Replaces the dendrite-version DomainOntology.  Concepts are organised
    into 8 groups mirroring the dendrite version so the hierarchy labeller
    and reasoning dashboard render correctly:

       1. Materials (Pb-free perovskites + paraelectric modifiers)
       2. Phase structures (R3c, P4bm, P4mm, Pm-3m, tungsten bronze)
       3. Microstructural parameters (grain size, GB, domain wall density)
       4. Phase-field variables (P, phi, eta)
       5. Electromechanical properties (stiffness, electrostriction, strain)
       6. Electrostatic & defect physics (E_local, space charge, vacancies)
       7. Energy-storage & breakdown metrics (Wrec, eta, Eb, Pmax, Pr, Ec)
       8. Degradation phenomena (fatigue, imprint, wake-up, treeing)
    """

    def __init__(self) -> None:
        self.concepts: Dict[str, ConceptNode] = {}
        self.relationships: List[Relationship] = []
        self.synonym_to_canonical: Dict[str, str] = {}
        self._build_ontology()

    # ------------------------------------------------------------------
    def _add_concept(
        self,
        canonical_name: str,
        concept_type: ConceptType,
        synonyms: Optional[Set[str]] = None,
        hypernyms: Optional[Set[str]] = None,
        hyponyms: Optional[Set[str]] = None,
        definition: str = "",
        related_processes: Optional[Set[str]] = None,
        related_properties: Optional[Set[str]] = None,
    ) -> None:
        self.concepts[canonical_name] = ConceptNode(
            canonical_name=canonical_name,
            concept_type=concept_type,
            synonyms=synonyms or set(),
            hypernyms=hypernyms or set(),
            hyponyms=hyponyms or set(),
            related_processes=related_processes or set(),
            related_properties=related_properties or set(),
            definition=definition,
        )

    # ------------------------------------------------------------------
    def _build_ontology(self) -> None:
        """Populate the concept dictionary and causal-edge graph."""

        # === 1. MATERIALS (Pb-free perovskites + modifiers) ===
        self._add_concept(
            "bnt_matrix", ConceptType.MATERIAL,
            synonyms={"bnt", "bi0.5na0.5tio3", "sodium bismuth titanate",
                      "na0.5bi0.5tio3", "nbt"},
            definition="Bi0.5Na0.5TiO3 — the canonical Pb-free ferroelectric "
                       "matrix; large Pr, moderate Tc (~320 C), strong "
                       "electrostrain near the MPB with BT.",
        )
        self._add_concept(
            "bt_matrix", ConceptType.MATERIAL,
            synonyms={"bt", "batio3", "barium titanate", "bto"},
            definition="BaTiO3 — the prototypical Pb-free perovskite "
                       "ferroelectric; classic tetragonal P4mm at room "
                       "temperature, Tc ~120 C.",
        )
        self._add_concept(
            "knn_matrix", ConceptType.MATERIAL,
            synonyms={"knn", "k0.5na0.5nbo3", "potassium sodium niobate",
                      "na0.5k0.5nbo3"},
            definition="K0.5Na0.5NbO3 — Pb-free piezoelectric perovskite; "
                       "high Curie temperature (~420 C) and polymorphic "
                       "phase boundary (PPT) with Li/Ta doping.",
        )
        self._add_concept(
            "bfo_matrix", ConceptType.MATERIAL,
            synonyms={"bfo", "bifeo3", "bismuth ferrite"},
            definition="BiFeO3 — multiferroic perovskite with very high "
                       "Tc (~825 C); used in high-temperature Pb-free "
                       "capacitor and memory applications.",
        )
        self._add_concept(
            "paraelectric_modifier", ConceptType.MATERIAL,
            synonyms={"paraelectric phase", "paraelectric end member",
                      "linear dielectric modifier", "srtio3", "srtio3 modifier",
                      "stio3", "bst", "(ba,sr)tio3",
                      "ba1-xsrx)tio3", "bns", "ba2+xsr1-x)ti4o15",
                      "strontium titanate"},
            definition="Non-ferroelectric end-member (e.g. SrTiO3, BaTiO3-"
                       "SrTiO3 solid solutions) added to a ferroelectric "
                       "matrix to break long-range polar order and convert "
                       "it into a relaxor for slim-loop energy storage.",
        )
        self._add_concept(
            "bnt_bt_solid_solution", ConceptType.MATERIAL,
            synonyms={"bnt-bt", "bnt-batio3", "0.94bnt-0.06bt"},
            definition="BNT-BaTiO3 solid solution; the 0.94BNT-0.06BT "
                       "composition sits at the MPB between rhombohedral "
                       "R3c and tetragonal P4bm, maximizing piezo response.",
        )
        self._add_concept(
            "bnt_bkt_solid_solution", ConceptType.MATERIAL,
            synonyms={"bnt-bkt", "bi0.5na0.5tio3-bi0.5k0.5tio3"},
            definition="BNT-Bi0.5K0.5TiO3 ternary; K-substitution raises "
                       "Tc and broadens the temperature stability window.",
        )
        self._add_concept(
            "knn_lt_ln_modified", ConceptType.MATERIAL,
            synonyms={"knn-lt", "knn-ln", "lithium-modified knn",
                      "k0.5na0.5)nbo3-litao3-linbo3"},
            definition="LiTaO3 / LiNbO3-modified KNN; classic PPT system "
                       "with d33 above 400 pC/N near room-temperature "
                       "orthorhombic-tetragonal transition.",
        )
        self._add_concept(
            "ttb_structure", ConceptType.PHASE_STRUCTURE,
            synonyms={"tungsten bronze", "tb structure", "sbn",
                      "sr0.5ba0.5)nb2o6", "srxbax)nbo3"},
            definition="Tetragonal tungsten-bronze (TTB) crystal structure "
                       "(e.g. Sr0.5Ba0.5Nb2O6); provides very high "
                       "breakdown strength and slim P-E loops for energy "
                       "storage capacitors.",
        )
        self._add_concept(
            "high_entropy_ferroelectric", ConceptType.MATERIAL,
            synonyms={"high-entropy ceramic", "entropy-stabilized ferroelectric",
                      "configurational-entropy ferroelectric", "hef"},
            definition="Pb-free ceramic with 5+ cations on the A- or B-site "
                       "producing high configurational entropy; breaks "
                       "long-range polar order into ergodic PNRs and yields "
                       "ultra-slim hysteresis for capacitive energy storage.",
        )

        # === 2. PHASE STRUCTURES (Crystallographic) ===
        self._add_concept(
            "r3c_phase", ConceptType.PHASE_STRUCTURE,
            synonyms={"r3c", "rhombohedral r3c", "rhombohedral phase"},
            definition="Rhombohedral R3c perovskite phase; the ground "
                       "state of BNT-rich compositions; supports a3--a3--a3 "
                       "oxygen octahedral tilts.",
        )
        self._add_concept(
            "p4bm_phase", ConceptType.PHASE_STRUCTURE,
            synonyms={"p4bm", "tetragonal p4bm", "non-polar tetragonal"},
            definition="Tetragonal P4bm phase (non-polar); appears in "
                       "BNT-rich compositions above the depolarization "
                       "temperature Td as an intermediate phase.",
        )
        self._add_concept(
            "p4mm_phase", ConceptType.PHASE_STRUCTURE,
            synonyms={"p4mm", "tetragonal p4mm", "ferroelectric tetragonal"},
            definition="Tetragonal P4mm ferroelectric phase; the room-"
                       "temperature phase of BaTiO3.",
        )
        self._add_concept(
            "pm3m_phase", ConceptType.PHASE_STRUCTURE,
            synonyms={"pm-3m", "cubic", "paraelectric cubic", "pm3m"},
            definition="Cubic Pm-3m paraelectric phase; the high-"
                       "temperature phase above the Curie temperature.",
        )
        self._add_concept(
            "morphotropic_phase_boundary", ConceptType.PHENOMENON,
            synonyms={"mpb", "morphotropic boundary", "mpb composition"},
            definition="Composition-driven phase boundary between two "
                       "ferroelectric phases (e.g. R3c and P4bm in BNT-BT) "
                       "where piezoelectric and electrostrain response "
                       "peaks due to easy polarization rotation.",
        )
        self._add_concept(
            "polymorphic_phase_transition", ConceptType.PHENOMENON,
            synonyms={"ppt", "polymorphic boundary", "temperature-driven mpb"},
            definition="Temperature-driven phase boundary in KNN-based "
                       "systems (e.g. orthorhombic-tetragonal) where "
                       "piezo response peaks; the KNN analogue of the MPB.",
        )

        # === 3. MICROSTRUCTURE & GRAIN GEOMETRY ===
        self._add_concept(
            "grain_size", ConceptType.MICROSTRUCTURE,
            synonyms={"grain diameter", "average grain size", "gs"},
            definition="Average crystallite diameter; controls domain wall "
                       "density, mechanical clamping, and breakdown strength.",
        )
        self._add_concept(
            "grain_boundary", ConceptType.MICROSTRUCTURE,
            synonyms={"gb", "grain boundary phase", "interface layer"},
            definition="Thin (~nm) intergranular phase between adjacent "
                       "grains; acts as a paraelectric / space-charge "
                       "barrier that suppresses polarization and blocks "
                       "leakage current.",
        )
        self._add_concept(
            "domain_wall_density", ConceptType.MICROSTRUCTURE,
            synonyms={"domain wall count", "wall density", "dwd"},
            definition="Areal density of 90 / 180 domain walls per unit "
                       "volume; scales inversely with grain size and "
                       "drives extrinsic dielectric / piezo response.",
        )
        self._add_concept(
            "polar_nanoregion", ConceptType.MICROSTRUCTURE,
            synonyms={"pnr", "pnrs", "polar nanometer region",
                      "polar nano region"},
            definition="Nanoscale (~nm) region of locally aligned "
                       "polarization embedded in a non-polar matrix; the "
                       "hallmark of relaxor ferroelectrics and the "
                       "structural origin of slim P-E loops.",
        )
        self._add_concept(
            "domain_variant", ConceptType.MICROSTRUCTURE,
            synonyms={"ferroelectric variant", "twin variant",
                      "domain structure"},
            definition="Crystallographic variant of a ferroelectric domain "
                       "(e.g. the 6 <100> variants of tetragonal P4mm or "
                       "the 8 <111> variants of rhombohedral R3c).",
        )
        self._add_concept(
            "geometric_confinement", ConceptType.PROCESS,
            synonyms={"confinement", "size effect", "clamping"},
            definition="Mechanical / dimensional restriction of domain "
                       "size by grain boundaries or thin-film substrates; "
                       "suppresses long-range order and stabilizes PNRs.",
        )
        self._add_concept(
            "domain_size", ConceptType.PARAMETER,
            synonyms={"domain width", "lamellar width"},
            definition="Characteristic width of a ferroelectric domain "
                       "lamella; bounded below by the equilibrium between "
                       "domain-wall energy and depolarization-field energy.",
        )

        # === 4. PHASE-FIELD VARIABLES ===
        self._add_concept(
            "polarization_vector", ConceptType.PARAMETER,
            synonyms={"p", "p vector", "spontaneous polarization",
                      "polarization order parameter", "ps"},
            definition="Vector order parameter P(x,t) representing local "
                       "spontaneous polarization; evolves under the "
                       "Landau-Khalatnikov equation toward the minimum "
                       "of the Landau-Devonshire free energy.",
        )
        self._add_concept(
            "order_parameter_phi", ConceptType.PARAMETER,
            synonyms={"phi", "phase indicator", "grain indicator",
                      "structural order parameter"},
            definition="Non-conserved order parameter distinguishing the "
                       "ferroelectric grain interior (phi=1) from the "
                       "grain boundary / paraelectric phase (phi=0); "
                       "SUPPRESSES P in the GB region.",
        )
        self._add_concept(
            "order_parameter_eta", ConceptType.PARAMETER,
            synonyms={"eta", "domain indicator", "variant indicator"},
            definition="Order parameter distinguishing active ferroelectric "
                       "domains (eta=1) from switched-off or amorphous "
                       "regions (eta=0); used for fatigue / imprint "
                       "modelling.",
        )
        self._add_concept(
            "landau_devonshire_free_energy", ConceptType.PROPERTY,
            synonyms={"ld free energy", "f_ld", "bulk ferroelectric energy",
                      "landau free energy"},
            definition="Polynomial expansion of the bulk free-energy "
                       "density in powers of P (alpha*P^2 + beta*P^4 + "
                       "gamma*P^6 ...) whose minima give the spontaneous "
                       "polarization of each ferroelectric phase.",
        )
        self._add_concept(
            "gradient_energy_coefficient", ConceptType.PROPERTY,
            synonyms={"kappa", "domain wall energy", "gradient coefficient",
                      "g_ij"},
            definition="Coefficient penalising |nabla P|^2; sets the "
                       "domain-wall thickness and energy per unit area.",
        )
        self._add_concept(
            "electrostatic_energy", ConceptType.PROPERTY,
            synonyms={"depolarization energy", "f_elec", "depolarization field energy"},
            definition="(1/2)*epsilon0*|E_dep|^2 energy stored in the "
                       "depolarization field arising from bound charges "
                       "at the surface or grain boundary.",
        )
        self._add_concept(
            "landau_khalatnikov_dynamics", ConceptType.METHOD,
            synonyms={"lk equation", "tdgl", "time-dependent ginzburg-landau",
                      "lk dynamics"},
            definition="gamma * dP/dt = -delta F / delta P — the "
                       "time-dependent Ginzburg-Landau equation that "
                       "evolves the polarization order parameter toward "
                       "the free-energy minimum.",
        )
        self._add_concept(
            "depolarization_field", ConceptType.PROPERTY,
            synonyms={"e_dep", "depolarizing field", "internal field"},
            definition="Internal electric field E_dep = -P/(epsilon0*epsilon_r) "
                       "arising from bound charges; opposes P and is "
                       "partially compensated by space charge or by "
                       "splitting into 180 domains.",
        )

        # === 5. ELECTROMECHANICAL PROPERTIES ===
        self._add_concept(
            "elastic_stiffness", ConceptType.PROPERTY,
            synonyms={"youngs modulus", "elastic modulus", "stiffness",
                      "e modulus", "c_ij"},
            definition="Mechanical stiffness of the ferroelectric phase; "
                       "higher stiffness yields higher von Mises stress "
                       "for a given eigenstrain and suppresses domain "
                       "switching (mechanical clamping).",
        )
        self._add_concept(
            "poissons_ratio", ConceptType.PROPERTY,
            synonyms={"nu", "poisson ratio", "compressibility"},
            definition="Ratio of transverse to axial strain; controls "
                       "the incompressible mechanical response of the "
                       "ceramic.",
        )
        self._add_concept(
            "electrostrictive_coefficient", ConceptType.PROPERTY,
            synonyms={"q_ij", "q coefficient", "electrostriction",
                      "electrostrictive coupling"},
            definition="Coefficient Q_ij coupling strain to P^2; "
                       "S_ij = Q_ijkl * P_k * P_l; provides the linear-"
                       "in-P^2 link between polarization and mechanical "
                       "strain (electromechanical coupling).",
        )
        self._add_concept(
            "spontaneous_strain", ConceptType.PROPERTY,
            synonyms={"s_s", "s0", "self-strain", "eigenstrain ferroelectric"},
            definition="Strain S = Q * P_s^2 spontaneously present in a "
                       "single-domain ferroelectric; sources the elastic "
                       "strain energy during domain switching.",
        )
        self._add_concept(
            "eigenstrain", ConceptType.PROPERTY,
            synonyms={"stress-free strain", "transformation strain",
                      "misfit strain"},
            definition="Stress-free strain assigned to each ferroelectric "
                       "variant (or to the GB phase); sources the "
                       "mechanical free energy via sigma:epsilon^e.",
        )
        self._add_concept(
            "elastic_strain_energy", ConceptType.PROPERTY,
            synonyms={"f_elas", "mechanical free energy", "strain energy density"},
            definition="(1/2)*sigma:epsilon^e energy stored in the "
                       "lattice during domain switching; raises the "
                       "switching barrier and suppresses further reversal.",
        )
        self._add_concept(
            "von_mises_stress", ConceptType.PROPERTY,
            synonyms={"vm stress", "von mises stress", "von mises",
                      "equivalent stress", "stress distribution",
                      "stress field"},
            definition="Scalar equivalent stress field; peak values "
                       "localize at domain walls and grain boundaries "
                       "and drive mechanical clamping of P.",
        )
        self._add_concept(
            "mechanical_clamping", ConceptType.PROCESS,
            synonyms={"clamping", "stress blocking", "mechanical suppression"},
            definition="Constraint of polarization switching by "
                       "neighbouring grains / matrix via the elastic "
                       "stress field; the ferroelectric analogue of "
                       "mechanical suppression in the dendrite ontology.",
        )
        self._add_concept(
            "dielectric_permittivity", ConceptType.PROPERTY,
            synonyms={"epsilon_r", "relative permittivity", "permittivity",
                      "dielectric constant"},
            definition="Relative dielectric permittivity epsilon_r; "
                       "controls the local electric field via E_local = "
                       "E_appl / epsilon_r and the recoverable energy "
                       "density via W ~ (1/2)*epsilon0*epsilon_r*E^2.",
        )

        # === 6. ELECTROSTATICS & DEFECT PHYSICS ===
        self._add_concept(
            "local_electric_field", ConceptType.PARAMETER,
            synonyms={"e_local", "effective field", "internal bias field",
                      "e_loc"},
            definition="Microscopic electric field E_local = E_appl + "
                       "E_dep + E_space_charge that actually drives "
                       "polarization switching; modified by depolarization "
                       "and space-charge fields.",
        )
        self._add_concept(
            "space_charge_density", ConceptType.PARAMETER,
            synonyms={"rho_sc", "space charge", "trapped charge",
                      "charge accumulation"},
            definition="Volume density of trapped electronic or ionic "
                       "charge at grain boundaries / domain walls; "
                       "screens or enhances E_local and is a key driver "
                       "of fatigue imprint.",
        )
        self._add_concept(
            "oxygen_vacancy", ConceptType.DEFECT,
            synonyms={"v_o", "vo", "voxygen", "oxygen vacancy",
                      "oxygen vacancy migration",
                      "oxygen vacancy concentration",
                      "anion vacancy"},
            definition="Anion vacancy V_O^{..}; the most mobile point "
                       "defect in perovskite oxides; migrates under "
                       "bipolar cycling and aggregates at domain walls, "
                       "pinning them and causing fatigue imprint.",
        )
        self._add_concept(
            "defect_dipole", ConceptType.DEFECT,
            synonyms={"defect pair", "v_o-fe pair", "vo-metal defect dipole",
                      "p_d"},
            definition="Aligned defect pair (e.g. V_O^{..} - Fe_{Ti}') "
                       "with an effective dipole moment P_D; aligns with "
                       "P_s during aging and produces an internal bias "
                       "field (imprint).",
        )
        self._add_concept(
            "bandgap", ConceptType.PROPERTY,
            synonyms={"e_g", "band gap", "optical gap", "eg"},
            definition="Electronic band gap of the ferroelectric; larger "
                       "Eg lowers intrinsic leakage and raises the "
                       "intrinsic breakdown strength (bandgap engineering "
                       "for capacitive energy storage).",
        )
        self._add_concept(
            "leakage_conductivity", ConceptType.PROPERTY,
            synonyms={"sigma_leak", "leakage current", "leakage loss",
                      "dc conductivity"},
            definition="DC electrical conductivity at the operating "
                       "field; reduces energy-storage efficiency eta and "
                       "triggers thermal runaway during bipolar cycling.",
        )
        self._add_concept(
            "curie_temperature", ConceptType.PROPERTY,
            synonyms={"tc", "curie temp", "ferroelectric transition temp"},
            definition="Temperature Tc of the ferroelectric-to-paraelectric "
                       "phase transition (e.g. ~120 C for BaTiO3, ~320 C "
                       "for BNT).",
        )
        self._add_concept(
            "depolarization_temperature", ConceptType.PROPERTY,
            synonyms={"td", "tdp", "depolarization temp"},
            definition="Temperature Td at which the macroscopic "
                       "polarization collapses in BNT-based compositions; "
                       "lower than Tc and the operational upper bound "
                       "for piezo use.",
        )

        # === 7. ENERGY-STORAGE & BREAKDOWN METRICS ===
        self._add_concept(
            "recoverable_energy_density", ConceptType.PROPERTY,
            synonyms={"wrec", "w_rec", "energy density", "recoverable energy",
                      "stored energy density"},
            definition="W_rec = integral(E dP) integrated along the "
                       "discharge branch of the P-E loop; the primary "
                       "energy-storage figure of merit for Pb-free "
                       "capacitors.",
        )
        self._add_concept(
            "energy_storage_efficiency", ConceptType.PROPERTY,
            synonyms={"eta", "efficiency", "storage efficiency",
                      "energy conversion efficiency"},
            definition="eta = W_rec / W_store = W_rec / (W_rec + W_loss); "
                       "ratio of recoverable to total stored energy, "
                       "set by hysteresis loss in the P-E loop.",
        )
        self._add_concept(
            "energy_loss_density", ConceptType.PROPERTY,
            synonyms={"w_loss", "wloss", "hysteresis loss",
                      "irreversible energy"},
            definition="W_loss = area enclosed by the P-E hysteresis "
                       "loop; the energy dissipated as heat per charge/"
                       "discharge cycle.",
        )
        self._add_concept(
            "maximum_polarization", ConceptType.PROPERTY,
            synonyms={"pmax", "p_max", "saturation polarization",
                      "psat"},
            definition="P_max reached at the peak applied field E_max; "
                       "the upper integration limit for W_rec.",
        )
        self._add_concept(
            "remnant_polarization", ConceptType.PROPERTY,
            synonyms={"pr", "p_r", "remnant polarization"},
            definition="P_r remaining at zero field after saturation; "
                       "small P_r is desirable for slim-loop energy "
                       "storage.",
        )
        self._add_concept(
            "coercive_field", ConceptType.PROPERTY,
            synonyms={"ec", "e_c", "coercive field strength"},
            definition="Field E_c at which P crosses zero during "
                       "discharge; small E_c is essential for slim-loop "
                       "energy storage.",
        )
        self._add_concept(
            "breakdown_strength", ConceptType.PROPERTY,
            synonyms={"eb", "e_b", "dielectric breakdown strength",
                      "breakdown field", "dbs"},
            definition="Maximum applied field E_b before dielectric "
                       "breakdown; the primary bottleneck for W_rec "
                       "(W_rec ~ (1/2)*epsilon0*epsilon_r*E_b^2).",
        )
        self._add_concept(
            "dielectric_loss", ConceptType.PROPERTY,
            synonyms={"tan delta", "tan_loss", "loss tangent", "tan d"},
            definition="tan(delta) = epsilon'' / epsilon'; the in-phase "
                       "loss component of the dielectric response; sets "
                       "the high-frequency efficiency.",
        )
        self._add_concept(
            "piezoelectric_coefficient", ConceptType.PROPERTY,
            synonyms={"d33", "d_33", "piezo coefficient", "d33 coefficient"},
            definition="d33 = dP / dsigma (longitudinal piezoelectric "
                       "charge coefficient); peaks near the MPB.",
        )
        self._add_concept(
            "electromechanical_coupling_factor", ConceptType.PROPERTY,
            synonyms={"kp", "k_p", "kt", "coupling coefficient", "k33"},
            definition="k_p = sqrt(W_mech / W_elec); fraction of electrical "
                       "energy converted to mechanical energy per cycle.",
        )
        self._add_concept(
            "electrostrain", ConceptType.PROPERTY,
            synonyms={"smax", "s_max", "field-induced strain",
                      "maximum strain"},
            definition="Field-induced strain S_max at the peak applied "
                       "field; the figure of merit for Pb-free actuator "
                       "applications.",
        )

        # === 8. PHENOMENA & DEGRADATION ===
        self._add_concept(
            "domain_switching", ConceptType.PHENOMENON,
            synonyms={"polarization reversal", "domain reversal",
                      "switching", "polarization switching"},
            definition="Reorientation of the polarization vector P between "
                       "ferroelectric variants under an applied field; "
                       "the core phenomenon driving hysteresis, electro-"
                       "strain and piezo response.",
        )
        self._add_concept(
            "domain_wall_motion", ConceptType.PROCESS,
            synonyms={"wall motion", "wall propagation", "domain wall pinning"},
            definition="Motion of 90 or 180 domain walls under an "
                       "applied field; the primary extrinsic contribution "
                       "to d33 and permittivity.",
        )
        self._add_concept(
            "polarization_rotation", ConceptType.PROCESS,
            synonyms={"p rotation", "polar rotation", "field-induced rotation"},
            definition="Continuous rotation of the polarization vector "
                       "(e.g. from <111> to <001>) under field; dominant "
                       "near the MPB and the source of giant electrostrain.",
        )
        self._add_concept(
            "relaxor_behavior", ConceptType.PHENOMENON,
            synonyms={"relaxor", "ergodic relaxor", "non-ergodic relaxor",
                      "relaxor ferroelectric"},
            definition="Frequency-dependent diffuse dielectric maximum "
                       "with no macroscopic phase transition; structural "
                       "origin = polar nanoregions (PNRs) embedded in a "
                       "paraelectric matrix.",
        )
        self._add_concept(
            "slim_pe_loop", ConceptType.PHENOMENON,
            synonyms={"slim loop", "slim hysteresis", "slim p-e loop",
                      "linear-like loop"},
            definition="P-E loop with small P_r and small E_c; minimizes "
                       "W_loss and maximises eta for energy storage. "
                       "Achieved by PNR-driven ergodic relaxor state.",
        )
        self._add_concept(
            "pinched_hysteresis", ConceptType.PHENOMENON,
            synonyms={"pinched loop", "double hysteresis", "constricted loop"},
            definition="P-E loop with two coercive fields (pinched in "
                       "the middle); characteristic signature of defect-"
                       "dipole pinning and a precursor to slim-loop "
                       "behaviour.",
        )
        self._add_concept(
            "wake_up_effect", ConceptType.PHENOMENON,
            synonyms={"wake-up", "wake up cycling", "field activation"},
            definition="Increase in switchable polarization and W_rec "
                       "during the first few bipolar cycles, due to "
                       "de-pinning of defect dipoles from domain walls.",
        )
        self._add_concept(
            "fatigue_imprint", ConceptType.PHENOMENON,
            synonyms={"imprint", "internal bias", "fatigue imprint",
                      "preferential polarization state"},
            definition="Loss of switchable polarization and build-up of "
                       "an internal bias field after many bipolar cycles; "
                       "caused by oxygen-vacancy migration and defect-"
                       "dipole alignment at domain walls.",
        )
        self._add_concept(
            "aging", ConceptType.PHENOMENON,
            synonyms={"aging effect", "domain aging", "time-dependent imprint"},
            definition="Slow evolution of the P-E loop toward a pinched "
                       "shape over hours/days at zero field, driven by "
                       "defect-dipole re-alignment with the local P_s.",
        )
        self._add_concept(
            "electrical_treeing", ConceptType.PHENOMENON,
            synonyms={"treeing", "dielectric tree", "electrical tree",
                      "treeing propagation"},
            definition="Filamentary breakdown channel that propagates "
                       "through the ceramic under high DC field; the "
                       "structural failure mode preceding catastrophic "
                       "dielectric breakdown.",
        )
        self._add_concept(
            "dielectric_breakdown", ConceptType.PHENOMENON,
            synonyms={"breakdown", "dielectric failure", "bd",
                      "catastrophic breakdown"},
            definition="Sudden loss of insulating capability above E_b; "
                       "may be intrinsic (avalanche), thermal (Joule), "
                       "or extrinsic (treeing along GBs).",
        )
        self._add_concept(
            "bipolar_cycling", ConceptType.PROCESS,
            synonyms={"bipolar fatigue cycling", "ac cycling",
                      "field cycling"},
            definition="Repeated reversal of the applied field polarity; "
                       "drives wake-up, fatigue imprint, and ultimately "
                       "electrical treeing in Pb-free capacitors.",
        )
        self._add_concept(
            "phase_transition", ConceptType.PHENOMENON,
            synonyms={"phase change", "structural transition", "ferroelectric transition"},
            definition="Thermally- or field-driven change between "
                       "ferroelectric / paraelectric phases (e.g. R3c <-> "
                       "P4bm in BNT at Td, P4mm <-> Pm-3m in BT at Tc).",
        )

        # === 9. METHODS ===
        self._add_concept(
            "phase_field_method", ConceptType.METHOD,
            synonyms={"phase field", "pf method", "variational method"},
            definition="Variational modelling framework evolving order "
                       "parameters (P, phi, eta) to minimise a coupled "
                       "Landau-Devonshire + gradient + elastic + "
                       "electrostatic free-energy functional.",
        )
        self._add_concept(
            "multiphysics_coupling", ConceptType.METHOD,
            synonyms={"coupled multiphysics", "multi-physics",
                      "electromechanical coupling model"},
            definition="Joint solution of Landau-Khalatnikov, elastic "
                       "equilibrium, and electrostatic (Poisson) equations; "
                       "the central thesis of ferroelectric phase-field.",
        )
        self._add_concept(
            "finite_element_analysis", ConceptType.METHOD,
            synonyms={"fea", "fem", "finite element"},
            definition="Numerical solver for the mechanical equilibrium "
                       "and Poisson equations; computes the von Mises "
                       "stress and E_local fields.",
        )
        self._add_concept(
            "domain_engineering", ConceptType.METHOD,
            synonyms={"domain texture engineering", "poling engineering"},
            definition="Deliberate control of domain variants by poling, "
                       "compositional grading, or epitaxial strain to "
                       "maximise piezo response or electrostrain.",
        )
        self._add_concept(
            "high_entropy_design", ConceptType.METHOD,
            synonyms={"high-entropy engineering", "entropy-stabilised design",
                      "configurational entropy engineering"},
            definition="A- or B-site mixing of 5+ cations to raise "
                       "configurational entropy; breaks long-range polar "
                       "order into ergodic PNRs for slim-loop energy storage.",
        )

        # Build synonym index + causal chains
        self._build_synonym_index()
        self._build_causal_chains()

    # ------------------------------------------------------------------
    def _build_synonym_index(self) -> None:
        self.synonym_to_canonical = {}
        for canonical, node in self.concepts.items():
            self.synonym_to_canonical[canonical.lower()] = canonical
            for syn in node.synonyms:
                self.synonym_to_canonical[syn.lower()] = canonical

    # ------------------------------------------------------------------
    def _build_causal_chains(self) -> None:
        """Causal edges mirroring the dendrite-version _build_causal_chains.

        Edges are grouped by physics theme.  Confidence values follow the
        same convention as the dendrite version: 0.5-0.95, where 0.95
        marks the strongest causal link.
        """
        chains: List[Tuple[str, RelationshipType, str, float]] = [

            # ---- Microstructure -> Domain Wall Behaviour ----
            ("grain_size",            RelationshipType.BOUNDS,    "domain_wall_density",       0.80),
            ("grain_size",            RelationshipType.INFLUENCES, "breakdown_strength",        0.75),
            ("grain_boundary",        RelationshipType.CONSTRAINS, "polarization_switching",    0.85),
            ("grain_boundary",        RelationshipType.SUPPRESSES, "polarization_vector",       0.80),
            ("polar_nanoregion",      RelationshipType.DRIVES,     "relaxor_behavior",          0.90),
            ("polar_nanoregion",      RelationshipType.DRIVES,     "slim_pe_loop",              0.85),
            ("geometric_confinement", RelationshipType.CONSTRAINS, "domain_size",               0.85),
            ("geometric_confinement", RelationshipType.STABILIZES,  "polar_nanoregion",          0.80),

            # ---- Electromechanics -> Clamping ----
            ("elastic_stiffness",             RelationshipType.INFLUENCES, "von_mises_stress",            0.85),
            ("electrostrictive_coefficient",  RelationshipType.MODIFIES,   "elastic_strain_energy",       0.90),
            ("spontaneous_strain",            RelationshipType.CAUSES,     "elastic_strain_energy",       0.85),
            ("eigenstrain",                   RelationshipType.CAUSES,     "elastic_strain_energy",       0.85),
            ("von_mises_stress",              RelationshipType.CONSTRAINS, "polarization_vector",         0.85),
            ("elastic_strain_energy",         RelationshipType.SUPPRESSES, "domain_switching",            0.80),
            ("mechanical_clamping",           RelationshipType.CONSTRAINS, "domain_switching",            0.90),
            ("dielectric_permittivity",       RelationshipType.INFLUENCES, "local_electric_field",        0.80),
            ("dielectric_permittivity",       RelationshipType.INFLUENCES, "recoverable_energy_density",  0.80),

            # ---- Phase-field logic ----
            ("order_parameter_phi",                RelationshipType.SUPPRESSES, "polarization_vector",        0.95),
            ("order_parameter_phi",                RelationshipType.SUPPRESSES, "domain_switching",           0.85),
            ("polarization_vector",                RelationshipType.DRIVES,     "domain_switching",           0.95),
            ("polarization_vector",                RelationshipType.CAUSES,     "spontaneous_strain",         0.85),
            ("polarization_vector",                RelationshipType.CAUSES,     "depolarization_field",       0.85),
            ("depolarization_field",               RelationshipType.SUPPRESSES, "polarization_vector",        0.80),
            ("gradient_energy_coefficient",        RelationshipType.MODIFIES,   "domain_wall_density",        0.70),

            # ---- Electrostatics & kinetics ----
            ("landau_khalatnikov_dynamics",        RelationshipType.DRIVES,     "domain_switching",           0.90),
            ("landau_devonshire_free_energy",      RelationshipType.DRIVES,     "domain_switching",           0.90),
            ("local_electric_field",               RelationshipType.DRIVES,     "domain_switching",           0.95),
            ("local_electric_field",               RelationshipType.DRIVES,     "polarization_rotation",      0.85),
            ("space_charge_density",               RelationshipType.INFLUENCES, "local_electric_field",       0.75),
            ("space_charge_density",               RelationshipType.CAUSES,     "fatigue_imprint",            0.80),
            ("defect_dipole",                      RelationshipType.PINNS,      "domain_wall_motion",         0.85),
            ("defect_dipole",                      RelationshipType.INITIATES,  "pinched_hysteresis",         0.85),
            ("defect_dipole",                      RelationshipType.CAUSES,     "aging",                      0.80),
            ("oxygen_vacancy",                     RelationshipType.PINNS,      "domain_wall_motion",         0.80),
            ("oxygen_vacancy",                     RelationshipType.CAUSES,     "fatigue_imprint",            0.85),
            ("oxygen_vacancy",                     RelationshipType.CAUSES,     "electrical_treeing",         0.85),

            # ---- Materials ----
            ("bnt_matrix",                          RelationshipType.FORMS,     "r3c_phase",                   0.90),
            ("bt_matrix",                           RelationshipType.FORMS,     "p4mm_phase",                  0.90),
            ("bnt_bt_solid_solution",               RelationshipType.TRANSITIONS_TO, "morphotropic_phase_boundary", 0.90),
            ("knn_lt_ln_modified",                  RelationshipType.TRANSITIONS_TO, "polymorphic_phase_transition", 0.85),
            ("paraelectric_modifier",               RelationshipType.ENABLES,   "relaxor_behavior",           0.80),
            ("paraelectric_modifier",               RelationshipType.ENABLES,   "slim_pe_loop",               0.80),
            ("ttb_structure",                       RelationshipType.ENABLES,   "breakdown_strength",         0.75),
            ("high_entropy_ferroelectric",          RelationshipType.ENABLES,   "relaxor_behavior",           0.85),
            ("high_entropy_ferroelectric",          RelationshipType.ENABLES,   "slim_pe_loop",               0.85),
            ("bfo_matrix",                          RelationshipType.STABILIZES, "polarization_vector",        0.75),

            # ---- Phase transitions ----
            ("r3c_phase",                           RelationshipType.TRANSITIONS_TO, "p4bm_phase",             0.85),
            ("p4mm_phase",                          RelationshipType.TRANSITIONS_TO, "pm3m_phase",             0.85),
            ("morphotropic_phase_boundary",         RelationshipType.DRIVES,    "piezoelectric_coefficient",  0.90),
            ("morphotropic_phase_boundary",         RelationshipType.DRIVES,    "electrostrain",              0.85),
            ("polymorphic_phase_transition",        RelationshipType.DRIVES,    "piezoelectric_coefficient",  0.85),

            # ---- Energy-storage metrics ----
            ("slim_pe_loop",                        RelationshipType.ENABLES,   "recoverable_energy_density", 0.90),
            ("slim_pe_loop",                        RelationshipType.ENABLES,   "energy_storage_efficiency",  0.90),
            ("breakdown_strength",                  RelationshipType.BOUNDS,    "recoverable_energy_density", 0.95),
            ("maximum_polarization",                RelationshipType.DRIVES,    "recoverable_energy_density", 0.85),
            ("remnant_polarization",                RelationshipType.INFLUENCES, "energy_loss_density",        0.80),
            ("coercive_field",                      RelationshipType.INFLUENCES, "energy_loss_density",        0.80),
            ("energy_loss_density",                 RelationshipType.CAUSES,    "energy_storage_efficiency",  0.85),
            ("domain_switching",                    RelationshipType.CAUSES,    "energy_loss_density",        0.75),
            ("leakage_conductivity",                RelationshipType.INFLUENCES, "energy_storage_efficiency", 0.80),
            ("bandgap",                             RelationshipType.INFLUENCES, "breakdown_strength",        0.80),
            ("bandgap",                             RelationshipType.INFLUENCES, "leakage_conductivity",      0.85),

            # ---- Degradation ----
            ("domain_switching",                    RelationshipType.CAUSES,    "fatigue_imprint",            0.80),
            ("bipolar_cycling",                     RelationshipType.CAUSES,    "wake_up_effect",             0.75),
            ("bipolar_cycling",                     RelationshipType.CAUSES,    "fatigue_imprint",            0.80),
            ("electrical_treeing",                  RelationshipType.CAUSES,    "dielectric_breakdown",       0.90),
            ("fatigue_imprint",                     RelationshipType.SUPPRESSES, "domain_switching",           0.80),

            # ---- Methods ----
            ("phase_field_method",                  RelationshipType.MODELS,    "domain_switching",           0.92),
            ("phase_field_method",                  RelationshipType.MODELS,    "relaxor_behavior",           0.85),
            ("multiphysics_coupling",               RelationshipType.COUPLES,   "elastic_strain_energy",      0.80),
            ("multiphysics_coupling",               RelationshipType.COUPLES,   "electrostatic_energy",       0.80),
            ("finite_element_analysis",             RelationshipType.COMPUTES,  "von_mises_stress",           0.85),
            ("finite_element_analysis",             RelationshipType.COMPUTES,  "local_electric_field",       0.85),
            ("domain_engineering",                  RelationshipType.ENABLES,   "piezoelectric_coefficient",  0.80),
            ("high_entropy_design",                 RelationshipType.ENABLES,   "relaxor_behavior",           0.85),
        ]
        for src, rel, tgt, conf in chains:
            self.relationships.append(
                Relationship(source=src, target=tgt, rel_type=rel,
                             confidence=abs(conf))
            )

    # ------------------------------------------------------------------
    def resolve_concept(self, text: str) -> Optional[str]:
        text_lower = text.lower().strip()
        if text_lower in self.synonym_to_canonical:
            return self.synonym_to_canonical[text_lower]
        normalized = self._normalize_text(text_lower)
        if normalized in self.synonym_to_canonical:
            return self.synonym_to_canonical[normalized]
        # Try common punctuation variants: spaces <-> underscores <-> hyphens
        for variant in (
            text_lower.replace("-", " "),
            text_lower.replace(" ", "-"),
            text_lower.replace(" ", "_"),
            text_lower.replace("_", " "),
            text_lower.replace("-", "_"),
            text_lower.replace("_", "-"),
            re.sub(r"\bs\b", "", text_lower),
            re.sub(r"\bes\b", "", text_lower),
        ):
            if variant in self.synonym_to_canonical:
                return self.synonym_to_canonical[variant]
        return None

    @staticmethod
    def _normalize_text(text: str) -> str:
        text = re.sub(r"\b(the|a|an|of|for|in|with|by|to|and|or|on|at)\b",
                      " ", text)
        return " ".join(text.split()).strip()

    def get_concept_type(self, name: str) -> ConceptType:
        if name in self.concepts:
            return self.concepts[name].concept_type
        return ConceptType.GENERAL

    def get_definition(self, name: str) -> str:
        if name in self.concepts:
            return self.concepts[name].definition
        return ""

    def infer_path(self, source: str, target: str,
                   max_depth: int = 3) -> List[List[str]]:
        paths: List[List[str]] = []
        visited: Set[str] = set()

        def dfs(cur: str, path: List[str], depth: int) -> None:
            if depth > max_depth:
                return
            if cur == target:
                paths.append(path.copy())
                return
            if cur in visited:
                return
            visited.add(cur)
            for r in self.relationships:
                if r.source == cur and r.confidence > 0.5:
                    path.append(r.target)
                    dfs(r.target, path, depth + 1)
                    path.pop()
            visited.discard(cur)

        dfs(source, [source], 0)
        return paths

    def get_related_concepts(self, name: str,
                             rel_type: Optional[RelationshipType] = None
                             ) -> List[Tuple[str, RelationshipType, float]]:
        out: List[Tuple[str, RelationshipType, float]] = []
        for r in self.relationships:
            if r.source == name and (rel_type is None or r.rel_type == rel_type):
                out.append((r.target, r.rel_type, r.confidence))
            elif r.target == name and (rel_type is None or r.rel_type == rel_type):
                out.append((r.source, r.rel_type, r.confidence))
        return out


# ============================================================================
# 4. LATENT MOE EXPERT LABELS  (32 experts — replaces DENDRITE_EXPERT_LABELS)
# ============================================================================
# Order matters: index i in this list corresponds to row i in EXPERT_CATEGORY
# below, and feeds the LatentMoE router.  Categories are aligned with the
# 5 QDWA pillars so the router-prior logic from the dendrite version still
# applies (5th pillar = numerical_models -> no dedicated experts; only
# influences the QDWA weight vector).
FERRO_EXPERT_LABELS: List[str] = [
    # --- Phase-field & thermodynamics (8) ---
    "Phase Field Method",                       # 0
    "Landau-Khalatnikov Dynamics",              # 1
    "Polarization Vector P",                    # 2
    "Order Parameter Phi (Grain/GB)",           # 3
    "Landau-Devonshire Free Energy",            # 4
    "Gradient Energy Coefficient",              # 5
    "Electrostatic Energy / Depolarization",    # 6
    "Electrostrictive Coupling",                # 7

    # --- Microstructure (8) ---
    "Grain Size",                               # 8
    "Grain Boundary",                           # 9
    "Domain Wall Density",                      # 10
    "Polar Nanoregion (PNR)",                   # 11
    "Morphotropic Phase Boundary",              # 12
    "Phase Fraction (R3c/P4bm)",                # 13
    "Domain Variant / 90-180 Switching",        # 14
    "Geometric Confinement",                    # 15

    # --- Electromechanics (8) ---
    "Elastic Stiffness (Young's Modulus)",      # 16
    "Poisson's Ratio",                          # 17
    "Von Mises Stress",                         # 18
    "Elastic Strain Energy",                    # 19
    "Spontaneous Strain",                       # 20
    "Eigenstrain (Electrostrictive)",           # 21
    "Mechanical Clamping",                      # 22
    "Dielectric Permittivity",                  # 23

    # --- Electrostatics & defects (8) ---
    "Local Electric Field",                     # 24
    "Space Charge Density",                     # 25
    "Oxygen Vacancy Migration",                 # 26
    "Defect Dipole (V_O-Metal)",                # 27
    "Breakdown Strength (Eb)",                  # 28
    "Bandgap Engineering",                      # 29
    "Leakage Conductivity",                     # 30
    "Fatigue Imprint / Electrical Treeing",     # 31
]


# ============================================================================
# 5. Pb-FREE COMPOSITION DATABASE  (replaces NUMERICAL_MODELS_PHYSICS)
# ----------------------------------------------------------------------------
# The dendrite version hardcoded six manuscript models (A-F).  The ferro-
# electric analogue hardcodes six canonical Pb-free composition families
# with their representative metrics, taken from published literature.
#
# These values are the *certain* knowledge baked into the app; the sidebar
# uploader (`composition_overrides.json`) extends or overrides them at
# runtime.  Field names mirror NUMERICAL_MODELS_PHYSICS so the existing
# similarity-matrix, radar-chart, and CSV-export helpers work unchanged.
# ============================================================================
FERROELECTRIC_COMPOSITION_NAMES: List[str] = [
    "BNT-BT (MPB)",
    "BNT-BKT-ST (Relaxor)",
    "KNN-LT-LN (PPT)",
    "BFO-BT (High-Tc)",
    "SBN Tungsten Bronze",
    "High-Entropy BNT-BT-ST-KNN",
]

GLOBAL_FERROELECTRIC_PROPERTIES: Dict[str, Any] = {
    # Landau-Devonshire coefficients (BNT-like, SI-friendly; alpha_11 < 0)
    "alpha_11": -3.2e7,        # J m^5 C^-2
    "alpha_12":  1.6e7,        # J m^5 C^-2
    "alpha_111": 1.4e9,        # J m^9 C^-4
    "alpha_112": 4.5e8,        # J m^9 C^-4
    "alpha_123": 1.4e9,        # J m^9 C^-4
    # Gradient coefficients (J m^3 C^-2)
    "g_11": 1.0e-10,
    "g_12": 5.0e-11,
    "g_44": 5.0e-11,
    # Electrostrictive Q_ij (m^4 C^-2)
    "q_11": 0.060,
    "q_12": -0.020,
    "q_44": 0.020,
    # Elastic stiffness (GPa) — cubic-tetragonal avg for perovskites
    "c_11_gpa": 220.0,
    "c_12_gpa": 120.0,
    "c_44_gpa": 60.0,
    "youngs_modulus_gpa": 130.0,
    "poissons_ratio": 0.30,
    # Background dielectric permittivity (paraelectric reference)
    "epsilon_r_background": 300.0,
    # Mobility / damping for LK dynamics (m^3 C^-1 s^-1)
    "lk_mobility_gamma": 1.0e-9,
    # Simulation constants
    "faraday_constant": 96485.0,
    "gas_constant": 8.314,
    "temperature_k": 300.0,
    "boltzmann_constant": 1.380649e-23,
}

FERROELECTRIC_COMPOSITIONS: Dict[str, Dict[str, Any]] = {
    "BNT-BT (MPB)": {
        "matrix": "bnt",
        "modifier": "bt",
        "composition_formula": "(Bi0.5Na0.5)0.94Ba0.06TiO3",
        "primary_phase": "r3c",
        "secondary_phase": "p4bm",
        "mpb_position": True,
        "grain_size_um": 1.5,
        "pmax_uc_cm2": 38.0,
        "pr_uc_cm2": 32.0,
        "ec_kv_cm": 32.0,
        "wrec_j_cm3": 0.32,
        "efficiency_pct": 55.0,
        "ebreakdown_kv_cm": 120.0,
        "d33_pc_n": 220.0,
        "tc_c": 320.0,
        "td_c": 180.0,
        "description": (
            "BNT-BT at the MPB (0.94BNT-0.06BT). Rhombohedral R3c + "
            "tetragonal P4bm coexistence; high d33 (~220 pC/N) and large "
            "electrostrain but high hysteresis -> low eta. Reference MPB "
            "system for piezo/actuator applications."
        ),
    },
    "BNT-BKT-ST (Relaxor)": {
        "matrix": "bnt",
        "modifier": "bkt + srtio3",
        "composition_formula": "0.78(Bi0.5Na0.5)TiO3-0.12(Bi0.5K0.5)TiO3-0.10SrTiO3",
        "primary_phase": "pnr",
        "secondary_phase": "p4bm",
        "mpb_position": False,
        "grain_size_um": 1.2,
        "pmax_uc_cm2": 32.0,
        "pr_uc_cm2": 5.0,
        "ec_kv_cm": 8.0,
        "wrec_j_cm3": 1.40,
        "efficiency_pct": 88.0,
        "ebreakdown_kv_cm": 180.0,
        "d33_pc_n": 90.0,
        "tc_c": 280.0,
        "td_c": 110.0,
        "description": (
            "BNT-BKT-ST relaxor ternary; SrTiO3 modifier breaks long-range "
            "order into ergodic PNRs. Slim P-E loop with Pr~5, large Wrec "
            "(~1.4 J/cm^3) and eta~88%. Reference slim-loop energy-storage "
            "system."
        ),
    },
    "KNN-LT-LN (PPT)": {
        "matrix": "knn",
        "modifier": "litao3 + linbo3",
        "composition_formula": "(K0.5Na0.5)NbO3 + LiTaO3 + LiNbO3",
        "primary_phase": "p4mm",
        "secondary_phase": "orthorhombic_ammm",
        "mpb_position": False,
        "grain_size_um": 2.0,
        "pmax_uc_cm2": 22.0,
        "pr_uc_cm2": 18.0,
        "ec_kv_cm": 18.0,
        "wrec_j_cm3": 0.45,
        "efficiency_pct": 60.0,
        "ebreakdown_kv_cm": 150.0,
        "d33_pc_n": 410.0,
        "tc_c": 420.0,
        "td_c": 250.0,
        "description": (
            "LiTaO3/LiNbO3-modified KNN at the PPT (orthorhombic-"
            "tetragonal). Very high d33 (~410 pC/N) and high Tc; the Pb-free "
            "piezo benchmark but hysteresis-limited energy storage."
        ),
    },
    "BFO-BT (High-Tc)": {
        "matrix": "bfo",
        "modifier": "bt",
        "composition_formula": "(0.7)BiFeO3-(0.3)BaTiO3",
        "primary_phase": "rhombohedral_r3c",
        "secondary_phase": "p4mm",
        "mpb_position": True,
        "grain_size_um": 1.0,
        "pmax_uc_cm2": 45.0,
        "pr_uc_cm2": 40.0,
        "ec_kv_cm": 60.0,
        "wrec_j_cm3": 0.65,
        "efficiency_pct": 50.0,
        "ebreakdown_kv_cm": 100.0,
        "d33_pc_n": 180.0,
        "tc_c": 600.0,
        "td_c": 400.0,
        "description": (
            "BFO-BT solid solution with very high Tc (~600 C); suitable for "
            "high-temperature Pb-free capacitors. Leakage is the main "
            "bottleneck (small bandgap of BFO)."
        ),
    },
    "SBN Tungsten Bronze": {
        "matrix": "sbn",
        "modifier": "none",
        "composition_formula": "Sr0.5Ba0.5Nb2O6",
        "primary_phase": "ttb",
        "secondary_phase": "ttb",
        "mpb_position": False,
        "grain_size_um": 3.0,
        "pmax_uc_cm2": 18.0,
        "pr_uc_cm2": 2.0,
        "ec_kv_cm": 5.0,
        "wrec_j_cm3": 2.10,
        "efficiency_pct": 92.0,
        "ebreakdown_kv_cm": 250.0,
        "d33_pc_n": 50.0,
        "tc_c": 80.0,
        "td_c": 60.0,
        "description": (
            "Sr0.5Ba0.5Nb2O6 tungsten-bronze. Open TTB structure gives "
            "very high Eb (~250 kV/cm) and slim loop -> Wrec up to ~2.1 J/cm^3 "
            "at eta~92%. Reference high-energy-density Pb-free system, but "
            "low Tc."
        ),
    },
    "High-Entropy BNT-BT-ST-KNN": {
        "matrix": "high_entropy",
        "modifier": "multi-cation",
        "composition_formula": "(Bi0.2Na0.2Ba0.2Sr0.2K0.2)TiO3",
        "primary_phase": "pnr",
        "secondary_phase": "p4bm",
        "mpb_position": False,
        "grain_size_um": 0.9,
        "pmax_uc_cm2": 28.0,
        "pr_uc_cm2": 3.0,
        "ec_kv_cm": 7.0,
        "wrec_j_cm3": 1.90,
        "efficiency_pct": 90.0,
        "ebreakdown_kv_cm": 220.0,
        "d33_pc_n": 70.0,
        "tc_c": 250.0,
        "td_c": 100.0,
        "description": (
            "5-cation A-site high-entropy perovskite. Configurational entropy "
            "stabilises ergodic PNRs across a wide temperature window. "
            "Ultra-slim loop; Wrec ~1.9 J/cm^3 at eta~90% with excellent "
            "temperature stability."
        ),
    },
}

COMPOSITION_TO_CONCEPT_KEY: Dict[str, str] = {
    "BNT-BT (MPB)":                    "bnt_bt_solid_solution",
    "BNT-BKT-ST (Relaxor)":            "bnt_bkt_solid_solution",
    "KNN-LT-LN (PPT)":                 "knn_lt_ln_modified",
    "BFO-BT (High-Tc)":                "bfo_matrix",
    "SBN Tungsten Bronze":             "ttb_structure",
    "High-Entropy BNT-BT-ST-KNN":      "high_entropy_ferroelectric",
}

PHYSICS_FIELD_TO_CONCEPT: Dict[str, str] = {
    "pmax_uc_cm2":         "maximum_polarization",
    "pr_uc_cm2":           "remnant_polarization",
    "ec_kv_cm":            "coercive_field",
    "wrec_j_cm3":          "recoverable_energy_density",
    "efficiency_pct":      "energy_storage_efficiency",
    "ebreakdown_kv_cm":    "breakdown_strength",
    "d33_pc_n":            "piezoelectric_coefficient",
    "tc_c":                "curie_temperature",
    "td_c":                "depolarization_temperature",
    "grain_size_um":       "grain_size",
    "youngs_modulus_gpa":  "elastic_stiffness",
    "poissons_ratio":      "poissons_ratio",
    "epsilon_r_background": "dielectric_permittivity",
    "alpha_11":            "landau_devonshire_free_energy",
    "alpha_111":           "landau_devonshire_free_energy",
    "g_11":                "gradient_energy_coefficient",
    "q_11":                "electrostrictive_coefficient",
}


def get_composition_physics(name: str,
                            overrides: Optional[Dict[str, Any]] = None
                            ) -> Dict[str, Any]:
    """Return the physics dict for a composition, applying user overrides."""
    base = dict(FERROELECTRIC_COMPOSITIONS.get(name, {}))
    if overrides and name in overrides:
        base.update(overrides[name])
    # Layer global constants on top so callers can access alpha_11 etc.
    for k, v in GLOBAL_FERROELECTRIC_PROPERTIES.items():
        base.setdefault(k, v)
    return base


def get_all_composition_physics(
    overrides: Optional[Dict[str, Any]] = None
) -> Dict[str, Dict[str, Any]]:
    return {n: get_composition_physics(n, overrides)
            for n in FERROELECTRIC_COMPOSITION_NAMES}


def composition_physics_to_text(name: str) -> str:
    """Flatten a composition's physics dict into a text blob for embedding."""
    p = get_composition_physics(name)
    parts = [name, p.get("description", "")]
    for k, v in p.items():
        if k == "description":
            continue
        parts.append(f"{k}: {v}")
    return ". ".join(parts)


# ============================================================================
# 6. PROBLEM DEFINITIONS  (FERROELECTRIC_RESEARCH_PROBLEMS)
# ============================================================================
FERROELECTRIC_RESEARCH_PROBLEMS: Dict[
    FerroProblem, FerroelectricProblemDefinition
] = {
    FerroProblem.RELAXOR_ENERGY_STORAGE: FerroelectricProblemDefinition(
        problem_id=FerroProblem.RELAXOR_ENERGY_STORAGE,
        title="Relaxor Energy Storage & PNR Dynamics",
        scientific_description=(
            "Optimizing recoverable energy density (W_rec) and efficiency "
            "(eta) via Polar Nanoregions (PNRs) and slim P-E loops in "
            "ergodic-relaxor Pb-free compositions."
        ),
        root_cause=(
            "Long-range ferroelectric order produces large P_r and high "
            "hysteresis loss (W_loss), suppressing eta and limiting W_rec."
        ),
        key_concepts=[
            "polar_nanoregion", "relaxor_behavior", "slim_pe_loop",
            "recoverable_energy_density", "energy_storage_efficiency",
            "landau_devonshire_free_energy", "local_electric_field",
            "breakdown_strength",
        ],
        key_relationships=[
            ("polar_nanoregion",          "DRIVES",     "relaxor_behavior"),
            ("polar_nanoregion",          "DRIVES",     "slim_pe_loop"),
            ("paraelectric_modifier",     "ENABLES",   "relaxor_behavior"),
            ("high_entropy_ferroelectric","ENABLES",   "slim_pe_loop"),
            ("slim_pe_loop",              "ENABLES",   "recoverable_energy_density"),
            ("breakdown_strength",        "BOUNDS",    "recoverable_energy_density"),
        ],
        solution_directions=[
            "High-entropy A/B-site co-doping to break long-range order",
            "Add paraelectric modifiers (SrTiO3, BNS, BaTiO3-SrTiO3)",
            "Refine grain size below 1 um to stabilize ergodic PNRs",
            "Multilayer / core-shell architecture to raise E_b",
        ],
        relevant_descriptors=[
            "dielectric_permittivity", "breakdown_strength",
            "leakage_conductivity", "bandgap",
        ],
        relevant_phenomena=[
            "relaxor_behavior", "slim_pe_loop",
            "pinched_hysteresis", "wake_up_effect",
        ],
        relevant_properties=[
            "recoverable_energy_density", "energy_storage_efficiency",
            "energy_loss_density", "maximum_polarization",
            "remnant_polarization", "coercive_field",
        ],
        example_queries=[
            "How do PNRs improve energy storage efficiency?",
            "What is the effect of high-entropy doping on W_rec?",
            "Why does SrTiO3 modification produce slim P-E loops in BNT?",
            "How does breakdown strength limit recoverable energy density?",
        ],
        visualization_focus=[
            "pnr_distribution", "slim_pe_loop",
            "energy_density_map", "breakdown_field_map",
        ],
    ),

    FerroProblem.DOMAIN_SWITCHING: FerroelectricProblemDefinition(
        problem_id=FerroProblem.DOMAIN_SWITCHING,
        title="Ferroelectric Domain Switching & MPB",
        scientific_description=(
            "Modeling polarization reversal, electrostrain, and phase "
            "transitions (e.g. R3c to P4bm) near the Morphotropic Phase "
            "Boundary in BNT-BT and BFO-BT systems."
        ),
        root_cause=(
            "Energy barriers between ferroelectric variants and mechanical "
            "clamping by neighbouring grains raise the switching threshold."
        ),
        key_concepts=[
            "polarization_vector", "landau_khalatnikov_dynamics",
            "elastic_strain_energy", "von_mises_stress",
            "morphotropic_phase_boundary", "domain_variant",
            "polarization_rotation", "electrostrictive_coefficient",
        ],
        key_relationships=[
            ("polarization_vector",        "DRIVES",      "domain_switching"),
            ("von_mises_stress",           "CONSTRAINS",  "polarization_vector"),
            ("elastic_strain_energy",      "SUPPRESSES",  "domain_switching"),
            ("morphotropic_phase_boundary","DRIVES",      "polarization_rotation"),
            ("bnt_bt_solid_solution",      "TRANSITIONS_TO", "morphotropic_phase_boundary"),
        ],
        solution_directions=[
            "Domain engineering via textured poling",
            "Strain relaxation through grain-size optimization",
            "MPB composition tuning (BNT-BT 0.06, BFO-BT 0.30)",
            "A/B-site co-doping to reduce clamping",
        ],
        relevant_descriptors=[
            "electrostrictive_coefficient", "spontaneous_strain",
            "eigenstrain", "domain_wall_density",
        ],
        relevant_phenomena=[
            "domain_switching", "phase_transition",
            "polarization_rotation", "domain_wall_motion",
        ],
        relevant_properties=[
            "piezoelectric_coefficient", "electromechanical_coupling_factor",
            "electrostrain", "coercive_field",
        ],
        example_queries=[
            "How does mechanical clamping affect the coercive field?",
            "Explain domain evolution at the MPB in BNT-BT.",
            "Why does polarization rotation dominate near the MPB?",
            "How does von Mises stress suppress domain switching?",
        ],
        visualization_focus=[
            "domain_wall_motion", "stress_distribution",
            "phase_fraction_map", "polarization_vector_field",
        ],
    ),

    FerroProblem.BREAKDOWN_AND_FATIGUE: FerroelectricProblemDefinition(
        problem_id=FerroProblem.BREAKDOWN_AND_FATIGUE,
        title="Breakdown Strength & Fatigue Degradation",
        scientific_description=(
            "Understanding electrical treeing, thermal breakdown, and "
            "fatigue imprint caused by oxygen vacancies, defect dipoles, "
            "and charge injection during bipolar cycling."
        ),
        root_cause=(
            "Charge accumulation at grain boundaries, oxygen-vacancy "
            "migration, and localized field enhancement lead to filamentary "
            "treeing and progressive loss of switchable polarization."
        ),
        key_concepts=[
            "oxygen_vacancy", "space_charge_density", "defect_dipole",
            "electrical_treeing", "dielectric_breakdown", "bandgap",
            "leakage_conductivity", "bipolar_cycling",
        ],
        key_relationships=[
            ("oxygen_vacancy",       "CAUSES",   "electrical_treeing"),
            ("oxygen_vacancy",       "CAUSES",   "fatigue_imprint"),
            ("space_charge_density", "INFLUENCES", "local_electric_field"),
            ("defect_dipole",        "PINNS",    "domain_wall_motion"),
            ("defect_dipole",        "CAUSES",   "pinched_hysteresis"),
            ("bipolar_cycling",      "CAUSES",   "fatigue_imprint"),
            ("bipolar_cycling",      "CAUSES",   "wake_up_effect"),
            ("electrical_treeing",   "CAUSES",   "dielectric_breakdown"),
        ],
        solution_directions=[
            "Bandgap engineering (e.g. BFO-BT) to suppress leakage",
            "Grain refinement to elongate the breakdown path",
            "Defect-chemistry control: A-site non-stoichiometry, acceptor/"
            "donor co-doping to compensate V_O^{..}",
            "Core-shell / multilayer architectures to redistribute E_local",
        ],
        relevant_descriptors=[
            "bandgap", "leakage_conductivity", "grain_size",
            "grain_boundary",
        ],
        relevant_phenomena=[
            "electrical_treeing", "fatigue_imprint",
            "wake_up_effect", "aging", "dielectric_breakdown",
        ],
        relevant_properties=[
            "breakdown_strength", "energy_storage_efficiency",
            "remnant_polarization", "coercive_field",
        ],
        example_queries=[
            "How do oxygen vacancies reduce breakdown strength?",
            "What causes fatigue imprint in BNT ceramics?",
            "Why does wake-up occur during early bipolar cycling?",
            "How does bandgap affect leakage and breakdown?",
        ],
        visualization_focus=[
            "vacancy_concentration_field",
            "electric_field_enhancement",
            "treeing_propagation",
            "defect_dipole_alignment",
        ],
    ),

    FerroProblem.MPB_ENGINEERING: FerroelectricProblemDefinition(
        problem_id=FerroProblem.MPB_ENGINEERING,
        title="Morphotropic Phase Boundary Engineering",
        scientific_description=(
            "Composition tuning near the MPB (R3c-P4bm in BNT-BT, "
            "R3c-P4mm in BFO-BT) or PPT in KNN to maximise piezo response "
            "and electrostrain through easy polarization rotation."
        ),
        root_cause=(
            "At the MPB, two ferroelectric phases are nearly degenerate in "
            "energy, allowing the polarization vector to rotate freely "
            "under applied field."
        ),
        key_concepts=[
            "morphotropic_phase_boundary", "polymorphic_phase_transition",
            "r3c_phase", "p4bm_phase", "p4mm_phase",
            "polarization_rotation", "piezoelectric_coefficient",
            "bnt_bt_solid_solution", "bfo_matrix",
        ],
        key_relationships=[
            ("bnt_bt_solid_solution",        "TRANSITIONS_TO", "morphotropic_phase_boundary"),
            ("knn_lt_ln_modified",           "TRANSITIONS_TO", "polymorphic_phase_transition"),
            ("morphotropic_phase_boundary",  "DRIVES",         "piezoelectric_coefficient"),
            ("morphotropic_phase_boundary",  "DRIVES",         "electrostrain"),
            ("r3c_phase",                    "TRANSITIONS_TO", "p4bm_phase"),
        ],
        solution_directions=[
            "BNT-BT 6 mol% MPB composition tuning",
            "BFO-BT 30 mol% MPB for high-Tc applications",
            "LiTaO3/LiNbO3 modification of KNN to shift PPT to room temperature",
            "Local-structure engineering to stabilize coexistence",
        ],
        relevant_descriptors=[
            "domain_variant", "domain_wall_density",
        ],
        relevant_phenomena=[
            "phase_transition", "polarization_rotation",
            "domain_switching",
        ],
        relevant_properties=[
            "piezoelectric_coefficient", "electromechanical_coupling_factor",
            "electrostrain", "curie_temperature",
        ],
        example_queries=[
            "Why does d33 peak at the MPB in BNT-BT?",
            "How does the KNN PPT differ from the BNT-BT MPB?",
            "What is the role of R3c-P4bm phase coexistence?",
            "How can MPB composition be tuned for high-temperature applications?",
        ],
        visualization_focus=[
            "phase_fraction_map", "polarization_rotation",
            "mpb_composition_diagram", "d33_composition_curve",
        ],
    ),

    FerroProblem.DEFECT_CHEMISTRY: FerroelectricProblemDefinition(
        problem_id=FerroProblem.DEFECT_CHEMISTRY,
        title="Defect Chemistry & Doping Engineering",
        scientific_description=(
            "A-site / B-site co-doping and defect-dipole engineering to "
            "control oxygen-vacancy concentration, modulate bandgap, and "
            "tailor internal bias fields (imprint) in Pb-free ceramics."
        ),
        root_cause=(
            "Intrinsic V_O^{..} concentration in perovskites sets leakage, "
            "fatigue rate, and imprint; controlled acceptor/donor doping "
            "can compensate or exploit this."
        ),
        key_concepts=[
            "oxygen_vacancy", "defect_dipole", "space_charge_density",
            "bandgap", "leakage_conductivity", "aging", "fatigue_imprint",
            "high_entropy_ferroelectric",
        ],
        key_relationships=[
            ("oxygen_vacancy",        "PINNS",    "domain_wall_motion"),
            ("defect_dipole",         "CAUSES",   "aging"),
            ("defect_dipole",         "INITIATES","pinched_hysteresis"),
            ("high_entropy_ferroelectric", "ENABLES", "relaxor_behavior"),
            ("bandgap",               "INFLUENCES","leakage_conductivity"),
        ],
        solution_directions=[
            "Mn / Fe acceptor doping to trap V_O^{..}",
            "High-entropy multi-cation mixing on A-site",
            "Donor-acceptor co-doping to flatten V_O concentration",
            "Bi-nonstoichiometry compensation in BNT",
        ],
        relevant_descriptors=[
            "bandgap", "leakage_conductivity",
        ],
        relevant_phenomena=[
            "aging", "fatigue_imprint", "pinched_hysteresis",
            "wake_up_effect",
        ],
        relevant_properties=[
            "breakdown_strength", "energy_storage_efficiency",
        ],
        example_queries=[
            "How does Mn doping reduce fatigue in BNT?",
            "What is the role of the V_O-Fe defect dipole?",
            "How does high-entropy design suppress oxygen-vacancy migration?",
            "Why does defect-dipole alignment produce imprint?",
        ],
        visualization_focus=[
            "defect_dipole_alignment", "vacancy_concentration_field",
            "imprint_field_map", "doping_composition_diagram",
        ],
    ),

    FerroProblem.GENERAL: FerroelectricProblemDefinition(
        problem_id=FerroProblem.GENERAL,
        title="General Pb-Free Ferroelectric Inquiry",
        scientific_description=(
            "General question about Pb-free ferroelectric domain switching "
            "and energy storage."
        ),
        root_cause="N/A",
        key_concepts=["domain_switching", "phase_field_method"],
        key_relationships=[],
        solution_directions=[],
        relevant_descriptors=[],
        relevant_phenomena=[],
        relevant_properties=[],
        example_queries=[
            "What factors affect W_rec and eta in Pb-free capacitors?",
            "Explain the phase-field model for ferroelectric domain switching.",
        ],
        visualization_focus=["general_overview"],
    ),

    FerroProblem.MULTI_PROBLEM: FerroelectricProblemDefinition(
        problem_id=FerroProblem.MULTI_PROBLEM,
        title="Multi-Pillar Ferroelectric Inquiry",
        scientific_description=(
            "Inquiry spanning multiple pillars (microstructure, electro-"
            "mechanics, thermodynamics, defects, energy storage)."
        ),
        root_cause="N/A",
        key_concepts=[],
        key_relationships=[],
        solution_directions=[],
        relevant_descriptors=[],
        relevant_phenomena=[],
        relevant_properties=[],
        example_queries=[],
        visualization_focus=["multi_pillar_comparison"],
    ),
}


# ============================================================================
# 7. QDWA CATEGORIES  (5 pillars — replaces FOUR_CATEGORIES etc.)
# ============================================================================
FERRO_CATEGORIES: List[str] = [
    "microstructure",
    "electromechanics",
    "thermodynamics",
    "electrostatics_defects",
    "energy_storage",
]

CATEGORY_DISPLAY: Dict[str, str] = {
    "microstructure":         "Microstructure",
    "electromechanics":       "Electromechanics",
    "thermodynamics":         "Thermodynamics",
    "electrostatics_defects": "Electrostatics & Defects",
    "energy_storage":         "Energy Storage",
}

# Map each FerroProblem to its dominant QDWA pillar.
PROBLEM_TO_CATEGORY: Dict[FerroProblem, Optional[str]] = {
    FerroProblem.DOMAIN_SWITCHING:        "electromechanics",
    FerroProblem.RELAXOR_ENERGY_STORAGE:  "energy_storage",
    FerroProblem.BREAKDOWN_AND_FATIGUE:   "electrostatics_defects",
    FerroProblem.MPB_ENGINEERING:         "thermodynamics",
    FerroProblem.DEFECT_CHEMISTRY:        "electrostatics_defects",
    FerroProblem.GENERAL:                 None,
    FerroProblem.MULTI_PROBLEM:           None,
}

# Each pillar's seed concepts (used to compute soft category anchors via
# SentenceTransformer mean embeddings — same logic as the dendrite version).
CATEGORY_SEEDS: Dict[str, List[str]] = {
    "microstructure": [
        "grain_size", "grain_boundary", "domain_wall_density",
        "polar_nanoregion", "domain_variant", "geometric_confinement",
        "domain_size",
    ],
    "electromechanics": [
        "elastic_stiffness", "poissons_ratio", "von_mises_stress",
        "elastic_strain_energy", "spontaneous_strain", "eigenstrain",
        "mechanical_clamping", "electrostrictive_coefficient",
    ],
    "thermodynamics": [
        "landau_devonshire_free_energy", "gradient_energy_coefficient",
        "landau_khalatnikov_dynamics", "phase_field_method",
        "morphotropic_phase_boundary", "polymorphic_phase_transition",
        "r3c_phase", "p4bm_phase", "p4mm_phase",
    ],
    "electrostatics_defects": [
        "local_electric_field", "depolarization_field",
        "electrostatic_energy", "space_charge_density", "oxygen_vacancy",
        "defect_dipole", "bandgap", "leakage_conductivity",
    ],
    "energy_storage": [
        "recoverable_energy_density", "energy_storage_efficiency",
        "energy_loss_density", "maximum_polarization", "remnant_polarization",
        "coercive_field", "breakdown_strength", "dielectric_permittivity",
        "dielectric_loss", "slim_pe_loop", "relaxor_behavior",
        "piezoelectric_coefficient", "electrostrain",
    ],
}

# 32 LatentMoE experts -> QDWA pillar mapping.
# Same shape as the dendrite-version EXPERT_CATEGORY list: index i of
# FERRO_EXPERT_LABELS maps to FERRO_EXPERT_CATEGORY[i].
FERRO_EXPERT_CATEGORY: List[str] = [
    "thermodynamics",          # 0  Phase Field Method
    "thermodynamics",          # 1  Landau-Khalatnikov Dynamics
    "thermodynamics",          # 2  Polarization Vector P
    "microstructure",          # 3  Order Parameter Phi (Grain/GB)
    "thermodynamics",          # 4  Landau-Devonshire Free Energy
    "thermodynamics",          # 5  Gradient Energy Coefficient
    "electrostatics_defects",  # 6  Electrostatic Energy / Depolarization
    "electromechanics",        # 7  Electrostrictive Coupling
    "microstructure",          # 8  Grain Size
    "microstructure",          # 9  Grain Boundary
    "microstructure",          # 10 Domain Wall Density
    "microstructure",          # 11 Polar Nanoregion (PNR)
    "thermodynamics",          # 12 Morphotropic Phase Boundary
    "microstructure",          # 13 Phase Fraction (R3c/P4bm)
    "electromechanics",        # 14 Domain Variant / 90-180 Switching
    "microstructure",          # 15 Geometric Confinement
    "electromechanics",        # 16 Elastic Stiffness
    "electromechanics",        # 17 Poisson's Ratio
    "electromechanics",        # 18 Von Mises Stress
    "electromechanics",        # 19 Elastic Strain Energy
    "electromechanics",        # 20 Spontaneous Strain
    "electromechanics",        # 21 Eigenstrain (Electrostrictive)
    "electromechanics",        # 22 Mechanical Clamping
    "electrostatics_defects",  # 23 Dielectric Permittivity
    "electrostatics_defects",  # 24 Local Electric Field
    "electrostatics_defects",  # 25 Space Charge Density
    "electrostatics_defects",  # 26 Oxygen Vacancy Migration
    "electrostatics_defects",  # 27 Defect Dipole (V_O-Metal)
    "energy_storage",          # 28 Breakdown Strength (Eb)
    "electrostatics_defects",  # 29 Bandgap Engineering
    "electrostatics_defects",  # 30 Leakage Conductivity
    "energy_storage",          # 31 Fatigue Imprint / Electrical Treeing
]


# ============================================================================
# 8. HIERARCHY PARENTS  (replaces _HIERARCHY_PARENTS)
# ----------------------------------------------------------------------------
# Maps each canonical concept name to (parent_display_label, tier).
# Used by get_hierarchy_label() so the sunburst chart and concept-node
# tooltips render the same hierarchical grouping as the dendrite version.
# ============================================================================
FERRO_HIERARCHY_PARENTS: Dict[str, Tuple[Optional[str], int]] = {
    # Roots
    "domain_switching":              (None, 0),
    "phase_field_method":            (None, 0),

    # Tier 1: Microstructure
    "grain_size":                    ("Microstructure", 1),
    "grain_boundary":                ("Microstructure", 1),
    "domain_wall_density":           ("Microstructure", 1),
    "polar_nanoregion":              ("Microstructure", 1),
    "domain_variant":                ("Microstructure", 1),
    "geometric_confinement":         ("Microstructure", 1),
    "domain_size":                   ("Microstructure", 1),

    # Tier 1: Phase Structures
    "r3c_phase":                     ("Phase Structures", 1),
    "p4bm_phase":                    ("Phase Structures", 1),
    "p4mm_phase":                    ("Phase Structures", 1),
    "pm3m_phase":                    ("Phase Structures", 1),
    "ttb_structure":                 ("Phase Structures", 1),

    # Tier 1: Materials
    "bnt_matrix":                    ("Materials", 1),
    "bt_matrix":                     ("Materials", 1),
    "knn_matrix":                    ("Materials", 1),
    "bfo_matrix":                    ("Materials", 1),
    "bnt_bt_solid_solution":         ("Materials", 1),
    "bnt_bkt_solid_solution":        ("Materials", 1),
    "knn_lt_ln_modified":            ("Materials", 1),
    "paraelectric_modifier":         ("Materials", 1),
    "high_entropy_ferroelectric":    ("Materials", 1),

    # Tier 1: Phase-Field Variables
    "polarization_vector":           ("Phase-Field Variables", 1),
    "order_parameter_phi":           ("Phase-Field Variables", 1),
    "order_parameter_eta":           ("Phase-Field Variables", 1),
    "landau_devonshire_free_energy": ("Phase-Field Variables", 1),
    "gradient_energy_coefficient":   ("Phase-Field Variables", 1),
    "electrostatic_energy":          ("Phase-Field Variables", 1),
    "landau_khalatnikov_dynamics":   ("Phase-Field Variables", 1),
    "depolarization_field":          ("Phase-Field Variables", 1),
    "multiphysics_coupling":         ("Phase-Field Variables", 1),

    # Tier 1: Electromechanics
    "elastic_stiffness":             ("Electromechanics", 1),
    "poissons_ratio":                ("Electromechanics", 1),
    "electrostrictive_coefficient":  ("Electromechanics", 1),
    "spontaneous_strain":            ("Electromechanics", 1),
    "eigenstrain":                   ("Electromechanics", 1),
    "elastic_strain_energy":         ("Electromechanics", 1),
    "von_mises_stress":              ("Electromechanics", 1),
    "mechanical_clamping":           ("Electromechanics", 1),
    "dielectric_permittivity":       ("Electromechanics", 1),
    "finite_element_analysis":       ("Electromechanics", 1),

    # Tier 1: Electrostatics & Defects
    "local_electric_field":          ("Electrostatics & Defects", 1),
    "space_charge_density":          ("Electrostatics & Defects", 1),
    "oxygen_vacancy":                ("Electrostatics & Defects", 1),
    "defect_dipole":                 ("Electrostatics & Defects", 1),
    "bandgap":                       ("Electrostatics & Defects", 1),
    "leakage_conductivity":          ("Electrostatics & Defects", 1),
    "curie_temperature":             ("Electrostatics & Defects", 1),
    "depolarization_temperature":    ("Electrostatics & Defects", 1),

    # Tier 1: Energy Storage Metrics
    "recoverable_energy_density":    ("Energy Storage Metrics", 1),
    "energy_storage_efficiency":     ("Energy Storage Metrics", 1),
    "energy_loss_density":           ("Energy Storage Metrics", 1),
    "maximum_polarization":          ("Energy Storage Metrics", 1),
    "remnant_polarization":          ("Energy Storage Metrics", 1),
    "coercive_field":                ("Energy Storage Metrics", 1),
    "breakdown_strength":            ("Energy Storage Metrics", 1),
    "dielectric_loss":               ("Energy Storage Metrics", 1),
    "piezoelectric_coefficient":     ("Energy Storage Metrics", 1),
    "electromechanical_coupling_factor": ("Energy Storage Metrics", 1),
    "electrostrain":                 ("Energy Storage Metrics", 1),

    # Tier 1: Phenomena
    "domain_switching":              ("Phenomena", 1),
    "domain_wall_motion":            ("Phenomena", 1),
    "polarization_rotation":         ("Phenomena", 1),
    "relaxor_behavior":              ("Phenomena", 1),
    "slim_pe_loop":                  ("Phenomena", 1),
    "pinched_hysteresis":            ("Phenomena", 1),
    "wake_up_effect":                ("Phenomena", 1),
    "fatigue_imprint":               ("Phenomena", 1),
    "aging":                         ("Phenomena", 1),
    "electrical_treeing":            ("Phenomena", 1),
    "dielectric_breakdown":          ("Phenomena", 1),
    "bipolar_cycling":               ("Phenomena", 1),
    "phase_transition":              ("Phenomena", 1),
    "morphotropic_phase_boundary":   ("Phenomena", 1),
    "polymorphic_phase_transition":  ("Phenomena", 1),

    # Tier 1: Methods
    "phase_field_method":            ("Methods", 1),
    "multiphysics_coupling":         ("Methods", 1),
    "finite_element_analysis":       ("Methods", 1),
    "domain_engineering":            ("Methods", 1),
    "high_entropy_design":           ("Methods", 1),
}


def get_hierarchy_label(concept_key: str, style: str = "arrow") -> str:
    """Mirror of the dendrite-version helper, for the ferroelectric ontology."""
    leaf = concept_key.replace("_", " ").title()
    entry = FERRO_HIERARCHY_PARENTS.get(concept_key)
    if entry is None or entry[0] is None or style == "leaf":
        return leaf
    parent_label = entry[0]
    sep = " -> " if style == "arrow" else " [" if style == "bracket" else " . "
    if style == "bracket":
        return f"{parent_label}{sep}{leaf}]"
    return f"{parent_label}{sep}{leaf}"


# ============================================================================
# 9. NLP PATTERNS  (keywords, regex patterns, descriptors)
# ============================================================================
FERROELECTRIC_KEYWORDS: List[str] = [
    # Materials
    "ferroelectric", "perovskite", "lead-free", "pb-free", "bnt",
    "batio3", "knn", "bifeo3", "sbn", "tungsten bronze",
    "high-entropy", "configurational entropy",
    "paraelectric modifier", "srtio3",
    # Phase structures
    "r3c", "p4bm", "p4mm", "pm-3m", "morphotropic phase boundary", "mpb",
    "polymorphic phase transition", "ppt", "phase transition",
    # Phase field & thermodynamics
    "phase field", "order parameter", "polarization", "domain", "pnrs",
    "polar nanoregion", "landau-devonshire", "free energy",
    "landau-khalatnikov", "depolarization field", "gradient energy",
    # Electromechanics
    "young's modulus", "elastic modulus", "poisson", "eigenstrain",
    "electrostriction", "electrostrictive", "spontaneous strain",
    "von mises", "stress", "clamping", "mechanical clamping",
    "elastic strain energy",
    # Electrostatics & defects
    "local electric field", "space charge", "oxygen vacancy",
    "defect dipole", "bandgap", "leakage current", "leakage conductivity",
    "curie temperature", "depolarization temperature",
    # Energy storage
    "wrec", "recoverable energy", "energy density", "efficiency", "eta",
    "eb", "breakdown strength", "breakdown field", "pmax", "pr",
    "ec", "coercive field", "remnant polarization", "slim loop",
    "slim p-e", "hysteresis", "pinched hysteresis", "tan delta",
    "dielectric loss", "dielectric permittivity", "permittivity",
    "d33", "piezoelectric", "electrostrain", "smax", "kp",
    # Phenomena & degradation
    "domain switching", "polarization reversal", "polarization rotation",
    "domain wall motion", "wake-up", "wake up", "fatigue", "imprint",
    "aging", "electrical treeing", "dielectric breakdown", "bipolar cycling",
    "relaxor", "ergodic relaxor", "non-ergodic",
    # Methods
    "multiphysics", "finite element", "fea", "domain engineering",
    "high-entropy design", "a-site doping", "b-site doping", "co-doping",
    # Solutions / engineering directions
    "mpb engineering", "defect chemistry", "grain refinement",
    "bandgap engineering", "core-shell", "multilayer capacitor",
]

FERROELECTRIC_QUANTITATIVE_PATTERNS: List[str] = [
    # Microstructure
    r"\b(?:domain\s+size|pnr\s+radius|grain\s+size|domain\s+wall\s+density)\b",
    # Energy storage
    r"\b(?:wrec|w_rec|recoverable\s+energy|energy\s+density|storage\s+density|efficiency|eta|wloss|w_loss)\b",
    # Breakdown
    r"\b(?:eb|e_b|breakdown\s+strength|breakdown\s+field|dbs)\b",
    # Polarization metrics
    r"\b(?:pmax|p_max|pr|p_r|psat|ec|e_c|coercive\s+field|remnant\s+polarization|saturation\s+polarization)\b",
    # Phase / structure
    r"\b(?:mpb|morphotropic\s+phase\s+boundary|ppt|polymorphic\s+phase\s+transition|r3c|p4bm|p4mm|pm[\s-]?3m)\b",
    # Entropy
    r"\b(?:high[\s-]?entropy|configurational\s+entropy|entropy[\s-]?stabilized)\b",
    # Piezo / strain
    r"\b(?:d33|d_33|kp|k_p|smax|s_max|electrostrain|piezoelectric\s+coefficient|electromechanical\s+coupling)\b",
    # Thermal
    r"\b(?:tc|t_c|curie\s+temp|td|t_d|depolarization\s+temp)\b",
    # Defects
    r"\b(?:oxygen\s+vacancy|v_o|vo\.\.|defect\s+dipole|space\s+charge)\b",
    # Materials
    r"\b(?:bnt|bnt-bt|bnt-bkt|bnt-bkt-st|knn|knn-lt|knn-ln|bfo|bfo-bt|sbn|srtio3|batio3|bto|high[\s-]?entropy\s+(?:ferroelectric|ceramic))\b",
    # Phase field
    r"\b(?:landau[\s-]?devonshire|landau[\s-]?khalatnikov|tdgl|phase[\s-]?field|order\s+parameter)\b",
    # Electromechanics
    r"\b(?:young\w*\s+modulus|elastic\s+modulus|poisson\w*\s+ratio|eigenstrain|von\s+mises|electrostrictive\s+coefficient|spontaneous\s+strain|elastic\s+strain\s+energy)\b",
    # Electrostatics
    r"\b(?:local\s+electric\s+field|depolarization\s+field|e_local|e_loc|space\s+charge\s+density|bandgap|e_g|leakage\s+(?:current|conductivity))\b",
    # Phenomena
    r"\b(?:domain\s+switching|polarization\s+(?:reversal|rotation)|domain\s+wall\s+motion|wake[\s-]?up|fatigue\s+imprint|electrical\s+treeing|dielectric\s+breakdown|pinched\s+hysteresis|slim\s+(?:p[\s-]?e\s+)?loop|relaxor\s+behavior|aging)\b",
]

FERRO_DESCRIPTOR_MAPPING: Dict[str, str] = {
    r"grain|domain[\s_]+(?:size|wall|variant)|pnr|polar[\s_]+nanoregion|microstructure|gb|grain[\s_]+boundary|geometric[\s_]+confinement|domain[\s_]+size|phase[\s_]+fraction|ttb|domain[\s_]+wall[\s_]+density":
        "microstructure",
    r"young|modulus|poisson|eigenstrain|von[\s_]+mises|stress|elastic|electrostrict|spontaneous[\s_]+strain|clamping|mechanical|electrostrictive[\s_]+coefficient":
        "electromechanics",
    r"landau|devonshire|khalatnikov|free[\s_]+energy|thermodynamic|phase[\s_]+field|order[\s_]+parameter|mpb|ppt|r3c|p4bm|p4mm|morphotropic|polymorphic|phase[\s_]+transition|polarization[\s_]+vector|polarization[\s_]+rotation|domain[\s_]+engineering":
        "thermodynamics",
    r"local[\s_]+electric[\s_]+field|depolarization|space[\s_]+charge|oxygen[\s_]+vacancy|defect[\s_]+dipole|bandgap|leakage|curie|depolarization[\s_]+temperature|electrostatic[\s_]+energy|defect[\s_]+chemistry":
        "electrostatics_defects",
    r"wrec|efficiency|energy[\s_]+storage|slim[\s_]+loop|relaxor|breakdown|eb|pmax|pr\b|ec\b|coercive|remnant|d33|piezoelectric|electrostrain|permittivity|tan[\s_]+delta|dielectric[\s_]+loss|energy[\s_]+loss|hysteresis|fatigue|imprint|aging|treeing|wake[\s_]+up|pinched":
        "energy_storage",
}

FERRO_QUERY_CATEGORIES: Dict[str, str] = {
    r"microstructure|grain|domain|pnrs?|polar\s+nanoregion|wall":                          "microstructure",
    r"landau|devonshire|khalatnikov|free\s+energy|thermodynamic|mpb|ppt|r3c|p4bm|p4mm":    "thermodynamics",
    r"von\s+mises|stress|eigenstrain|electrostriction|clamping|elastic|modulus":           "electromechanics",
    r"breakdown|eb|treeing|fatigue|oxygen\s+vacancy|defect|imprint|bandgap|leakage":       "electrostatics_defects",
    r"wrec|efficiency|energy\s+storage|slim\s+loop|relaxor|pmax|pr|ec|d33|piezoelectric":  "energy_storage",
}


# ============================================================================
# 10. HELPER FUNCTIONS  (extraction, normalization, categorization)
# ============================================================================
def extract_ferroelectric_concepts_from_text(text: str) -> List[str]:
    """Extract ferroelectric concepts from free text using the patterns above."""
    concepts: Set[str] = set()
    text_lower = text.lower()
    for pattern in FERROELECTRIC_QUANTITATIVE_PATTERNS:
        for m in re.findall(pattern, text, re.I):
            concept = m.lower().strip().rstrip(".").rstrip(",")
            if len(concept.split()) >= 1 and len(concept) > 3:
                concepts.add(concept)
    for kw in FERROELECTRIC_KEYWORDS:
        if kw in text_lower:
            concepts.add(kw)
    return list(concepts)


def is_valid_ferroelectric_concept(concept: str) -> bool:
    concept_lower = concept.lower()
    has_domain = any(kw in concept_lower for kw in FERROELECTRIC_KEYWORDS)
    has_pattern = any(
        re.search(p, concept, re.I) for p in FERROELECTRIC_QUANTITATIVE_PATTERNS
    )
    generic_terms = {
        "study", "analysis", "effect", "role", "investigation",
        "research", "method", "approach", "paper", "work", "using",
        "based", "novel", "new", "recent", "various", "different",
        "significant", "important",
    }
    has_generic = any(t in concept_lower.split() for t in generic_terms)
    words = concept.split()
    if len(words) < 2 or len(words) > 10:
        return False
    return (has_domain or has_pattern) and not has_generic


def normalize_ferroelectric_concept(concept: str) -> str:
    """Map free-text variants to canonical concept keys."""
    c = concept.lower().strip()

    # Materials
    c = re.sub(r"\bbnt[\s-]?bt\b",           "bnt_bt_solid_solution",       c)
    c = re.sub(r"\bbnt[\s-]?bkt(?:[\s-]?st)?\b",
                                               "bnt_bkt_solid_solution",     c)
    c = re.sub(r"\bknn[\s-]?lt(?:[\s-]?ln)?\b",
                                               "knn_lt_ln_modified",         c)
    c = re.sub(r"\bbfo[\s-]?bt\b",           "bfo_matrix",                  c)
    c = re.sub(r"\b(?:bnt|bi0\.5na0\.5tio3|nbt)\b",
                                               "bnt_matrix",                 c)
    c = re.sub(r"\b(?:bt|batio3|bto)\b",     "bt_matrix",                   c)
    c = re.sub(r"\b(?:knn|k0\.5na0\.5nbo3)\b",
                                               "knn_matrix",                 c)
    c = re.sub(r"\b(?:bfo|bifeo3)\b",        "bfo_matrix",                  c)
    c = re.sub(r"\bsrtio3\b",                "paraelectric_modifier",      c)
    c = re.sub(r"\b(?:sbn|sr0\.5ba0\.5nb2o6|tungsten\s+bronze|ttb)\b",
                                               "ttb_structure",              c)
    c = re.sub(r"\bhigh[\s-]?entropy\s+(?:ferroelectric|ceramic)\b",
                                               "high_entropy_ferroelectric", c)

    # Phase structures
    c = re.sub(r"\br3c\b",                   "r3c_phase",                   c)
    c = re.sub(r"\bp4bm\b",                  "p4bm_phase",                  c)
    c = re.sub(r"\bp4mm\b",                  "p4mm_phase",                  c)
    c = re.sub(r"\bpm[\s-]?3m\b",            "pm3m_phase",                  c)
    c = re.sub(r"\bmpb\b|morphotropic\s+phase\s+boundary\b",
                                               "morphotropic_phase_boundary",c)
    c = re.sub(r"\bppt\b|polymorphic\s+phase\s+transition\b",
                                               "polymorphic_phase_transition",c)

    # Phase-field variables
    c = re.sub(r"\bpolarization\s+(?:vector|order\s+parameter)\b",
                                               "polarization_vector",        c)
    c = re.sub(r"\border\s+parameter\s+phi\b|order_parameter_phi\b",
                                               "order_parameter_phi",        c)
    c = re.sub(r"\border\s+parameter\s+eta\b|order_parameter_eta\b",
                                               "order_parameter_eta",        c)
    c = re.sub(r"\blandau[\s-]?devonshire\s+free\s+energy\b",
                                               "landau_devonshire_free_energy",c)
    c = re.sub(r"\bgradient\s+energy\s+coefficient\b",
                                               "gradient_energy_coefficient",c)
    c = re.sub(r"\blandau[\s-]?khalatnikov\s+dynamics\b",
                                               "landau_khalatnikov_dynamics",c)
    c = re.sub(r"\bdepolarization\s+field\b",
                                               "depolarization_field",       c)

    # Electromechanics
    c = re.sub(r"\b(?:young\w*\s+modulus|elastic\s+modulus|elastic\s+stiffness)\b",
                                               "elastic_stiffness",          c)
    c = re.sub(r"\bpoisson\w*\s+ratio\b",    "poissons_ratio",              c)
    c = re.sub(r"\beigenstrain\b",           "eigenstrain",                 c)
    c = re.sub(r"\belectrostrictive\s+coefficient\b",
                                               "electrostrictive_coefficient",c)
    c = re.sub(r"\bspontaneous\s+strain\b",  "spontaneous_strain",          c)
    c = re.sub(r"\belastic\s+strain\s+energy\b",
                                               "elastic_strain_energy",      c)
    c = re.sub(r"\bvon\s+mises\s+stress\b",  "von_mises_stress",            c)
    c = re.sub(r"\bmechanical\s+clamping\b", "mechanical_clamping",         c)
    c = re.sub(r"\bdielectric\s+permittivity\b|relative\s+permittivity\b",
                                               "dielectric_permittivity",    c)

    # Electrostatics & defects
    c = re.sub(r"\blocal\s+electric\s+field\b|e_local\b|e_loc\b",
                                               "local_electric_field",       c)
    c = re.sub(r"\bspace\s+charge(?:\s+density)?\b",
                                               "space_charge_density",       c)
    c = re.sub(r"\boxygen\s+vacancy\b|\bv_o\b|\bvo\.\.\b",
                                               "oxygen_vacancy",             c)
    c = re.sub(r"\bdefect\s+dipole\b",       "defect_dipole",               c)
    c = re.sub(r"\bbandgap\b|\be_g\b|\bband\s+gap\b",
                                               "bandgap",                    c)
    c = re.sub(r"\bleakage\s+(?:current|conductivity)\b",
                                               "leakage_conductivity",      c)
    c = re.sub(r"\bcurie\s+temp(?:erature)?\b|\btc\b",
                                               "curie_temperature",          c)
    c = re.sub(r"\bdepolarization\s+temp(?:erature)?\b|\btd\b",
                                               "depolarization_temperature", c)

    # Energy storage metrics
    c = re.sub(r"\bwrec\b|w_rec\b|recoverable\s+energy\s+density\b",
                                               "recoverable_energy_density", c)
    c = re.sub(r"\benergy\s+storage\s+efficiency\b|\beta\b",
                                               "energy_storage_efficiency",  c)
    c = re.sub(r"\bwloss\b|w_loss\b|energy\s+loss\s+density\b|hysteresis\s+loss\b",
                                               "energy_loss_density",        c)
    c = re.sub(r"\bpmax\b|p_max\b|saturation\s+polarization\b",
                                               "maximum_polarization",       c)
    c = re.sub(r"\bpr\b|p_r\b|remnant\s+polarization\b",
                                               "remnant_polarization",       c)
    c = re.sub(r"\bec\b|e_c\b|coercive\s+field\b",
                                               "coercive_field",             c)
    c = re.sub(r"\beb\b|e_b\b|breakdown\s+(?:strength|field)\b",
                                               "breakdown_strength",         c)
    c = re.sub(r"\btan\s+delta\b|loss\s+tangent\b|dielectric\s+loss\b",
                                               "dielectric_loss",            c)
    c = re.sub(r"\bd33\b|d_33\b|piezoelectric\s+coefficient\b",
                                               "piezoelectric_coefficient",  c)
    c = re.sub(r"\bkp\b|k_p\b|electromechanical\s+coupling\s+factor\b",
                                               "electromechanical_coupling_factor", c)
    c = re.sub(r"\bsmax\b|s_max\b|electrostrain\b",
                                               "electrostrain",              c)

    # Phenomena
    c = re.sub(r"\bdomain\s+switching\b|polarization\s+(?:reversal|switching)\b",
                                               "domain_switching",           c)
    c = re.sub(r"\bdomain\s+wall\s+motion\b",
                                               "domain_wall_motion",         c)
    c = re.sub(r"\bpolarization\s+rotation\b",
                                               "polarization_rotation",      c)
    c = re.sub(r"\brelaxor\s+behavior\b|relaxor\s+ferroelectric\b",
                                               "relaxor_behavior",           c)
    c = re.sub(r"\bslim\s+(?:p[\s-]?e\s+)?loop\b|slim\s+hysteresis\b",
                                               "slim_pe_loop",               c)
    c = re.sub(r"\bpinched\s+hysteresis\b|pinched\s+loop\b",
                                               "pinched_hysteresis",         c)
    c = re.sub(r"\bwake[\s-]?up(?:\s+effect)?\b",
                                               "wake_up_effect",             c)
    c = re.sub(r"\bfatigue\s+imprint\b|imprint\b",
                                               "fatigue_imprint",            c)
    c = re.sub(r"\baging\b",                  "aging",                       c)
    c = re.sub(r"\belectrical\s+treeing\b",   "electrical_treeing",          c)
    c = re.sub(r"\bdielectric\s+breakdown\b", "dielectric_breakdown",        c)
    c = re.sub(r"\bbipolar\s+cycling\b",      "bipolar_cycling",             c)
    c = re.sub(r"\bphase\s+transition\b",     "phase_transition",            c)

    # Methods
    c = re.sub(r"\bphase[\s-]?field\s+method\b",
                                               "phase_field_method",         c)
    c = re.sub(r"\bmultiphysics\s+coupling\b|multi[\s-]?physics\b",
                                               "multiphysics_coupling",      c)
    c = re.sub(r"\bfinite\s+element\s+analysis\b|\bfea\b|\bfem\b",
                                               "finite_element_analysis",    c)
    c = re.sub(r"\bdomain\s+engineering\b",   "domain_engineering",          c)
    c = re.sub(r"\bhigh[\s-]?entropy\s+design\b|entropy[\s-]?stabilized\s+design\b",
                                               "high_entropy_design",        c)
    return c


def categorize_ferroelectric_concept(concept: str) -> str:
    """Return the QDWA pillar a concept belongs to."""
    concept_lower = concept.lower()
    for pattern, category in FERRO_DESCRIPTOR_MAPPING.items():
        if re.search(pattern, concept_lower, re.I):
            return category
    return "general"


def get_ferroelectric_category_color(concept: str,
                                     cmap_colors: Optional[List[str]] = None
                                     ) -> str:
    if cmap_colors:
        return cmap_colors[hash(concept) % len(cmap_colors)]
    cat = categorize_ferroelectric_concept(concept)
    color_map = {
        "microstructure":         "#1f77b4",
        "electromechanics":       "#d62728",
        "thermodynamics":         "#2ca02c",
        "electrostatics_defects": "#9467bd",
        "energy_storage":         "#ff7f0e",
        "general":                "#c5b0d5",
    }
    return color_map.get(cat, "#7f7f7f")


# ============================================================================
# 11. PUBLIC ENTRY POINT  (drop-in replacements for dendrite-version helpers)
# ============================================================================
def build_ferroelectric_ontology() -> FerroelectricOntology:
    """Construct and return a populated FerroelectricOntology instance.

    This is the entry point the parent Streamlit app should call instead of
    `DomainOntology()` from the dendrite version.  It returns an instance
    whose `concepts`, `relationships`, and `synonym_to_canonical` attributes
    have the same shape as the dendrite-version DomainOntology, so every
    downstream component (AdvancedConceptResolver, EnhancedConceptExtractor,
    ReasoningEnhancedGraphBuilder, LatentMoEKGExtractor) works unchanged.
    """
    return FerroelectricOntology()


# Backwards-compatible aliases — let callers keep using the dendrite names
# while the underlying class is the ferroelectric version.  This means
# dropping this file in is sufficient; no other rename is required.
DomainOntology                = FerroelectricOntology
BatteryProblem                = FerroProblem
BatteryProblemDefinition      = FerroelectricProblemDefinition
DENDRITE_EXPERT_LABELS        = FERRO_EXPERT_LABELS
DENDRITE_RESEARCH_PROBLEMS    = FERROELECTRIC_RESEARCH_PROBLEMS
DENDRITE_KEYWORDS             = FERROELECTRIC_KEYWORDS
DENDRITE_QUANTITATIVE_PATTERNS = FERROELECTRIC_QUANTITATIVE_PATTERNS
DENDRITE_DESCRIPTOR_MAPPING   = FERRO_DESCRIPTOR_MAPPING
FOUR_CATEGORIES               = FERRO_CATEGORIES
EXPERT_CATEGORY               = FERRO_EXPERT_CATEGORY
_HIERARCHY_PARENTS            = FERRO_HIERARCHY_PARENTS


# ============================================================================
# 12. SELF-TEST
# ============================================================================
if __name__ == "__main__":
    onto = FerroelectricOntology()
    print(f"Concepts:    {len(onto.concepts):3d}")
    print(f"Edges:       {len(onto.relationships):3d}")
    print(f"Synonyms:    {len(onto.synonym_to_canonical):4d}")
    print(f"Experts:     {len(FERRO_EXPERT_LABELS):3d}")
    print(f"Categories:  {len(FERRO_CATEGORIES):3d}  -> {FERRO_CATEGORIES}")
    print(f"Problems:    {len(FERROELECTRIC_RESEARCH_PROBLEMS):3d}")
    print(f"Compositions:{len(FERROELECTRIC_COMPOSITIONS):3d}")

    # Spot-check resolver
    for q in ["PNR", "Wrec", "oxygen vacancy", "BNT-BT", "MPB",
              "von Mises stress", "SrTiO3"]:
        r = onto.resolve_concept(q)
        print(f"  '{q:20s}' -> {r}")

    # Spot-check categorizer
    for c in ["polar_nanoregion", "wrec", "oxygen_vacancy",
              "morphotropic_phase_boundary", "von_mises_stress"]:
        print(f"  cat('{c}') = {categorize_ferroelectric_concept(c)}")

    # Spot-check hierarchy label
    print("Hierarchy sample:")
    for k in ["polar_nanoregion", "wrec", "r3c_phase", "bnt_matrix",
              "oxygen_vacancy", "domain_switching"]:
        print(f"  {k:30s} -> {get_hierarchy_label(k)}")
