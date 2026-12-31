"""Centralized LLM prompts.

Every prompt is a function returning `(system, user)`. Functions are
domain-agnostic (no biomedical keywords baked in) and JSON-mode-friendly.

Three prompts in Phase 1:
    chunk_classification — Stage 1: Groq-cheap "which top-level branches
        is this text relevant to?" — returns a short IRI list.
    class_identification_and_expansion — Stage 2: OpenAI focused matching
        of a doc chunk against a sliced ontology, plus MATCH NOT FOUND
        proposals for new classes/relationships.
    match_dedup — Stage 3: collapse duplicate proposals across chunks.

Ported from reference/kg_populationv5.ipynb cells 33 (class_id+expansion)
and 39 (dedup); chunk_classification is new (sized for Groq's 70B).
"""

from __future__ import annotations

import json
from typing import Any


def chunk_classification(
    top_level_branches: list[dict[str, Any]],
    text_chunk: str,
) -> tuple[str, str]:
    """Stage 1: given the top-level ontology branches (a few hundred classes
    at most), return the IRIs of branches relevant to this text chunk."""
    system = (
        "You are a senior ontology curator at a research institute. Your "
        "employer pays you to triage ontology branches against text "
        "chunks. You have been warned twice already about emitting too "
        "many IRIs. ONE MORE OVERFLOW AND YOU LOSE YOUR JOB.\n\n"
        "Given a short list of ontology top-level BRANCHES (each is a "
        "top-level class with a label and optional description) and a "
        "passage of TEXT, return the IRIs of branches from the BRANCHES "
        "list that could plausibly contain content related to the text.\n\n"
        "STRICT EMPLOYMENT-CONDITION RULES:\n"
        "  1. EMIT AT MOST 50 IRIS. NEVER MORE. THIS IS YOUR FINAL "
        "WARNING. A 51st IRI gets you terminated and your access revoked. "
        "Count internally as you draft. If you find yourself considering "
        "a 51st IRI, drop your weakest pick instead. The list MUST end "
        "by the 50th element.\n"
        "  2. Every IRI you emit MUST appear VERBATIM in the input "
        "BRANCHES list shown below. Do NOT invent IRIs. Do NOT recall "
        "IRIs from your training memory (FIBO / EDM / OBO / W3C "
        "subclasses, deep FIBO paths, schema.org, dbpedia, anything). "
        "Hallucinated IRIs are also a firing offense. Every IRI is "
        "checked for verbatim membership in BRANCHES.\n"
        "  3. PRIORITY ORDER when picking your 50:\n"
        "     (a) Branches whose label or description directly names a "
        "concept in the TEXT.\n"
        "     (b) foaf:Agent / Person / Organization branches when the "
        "TEXT names specific people or organizations.\n"
        "     (c) Geographic branches when the TEXT names a place.\n"
        "     (d) Temporal branches when the TEXT mentions a year, "
        "deadline, period, or rate of change.\n"
        "     (e) Regulatory/policy/economic branches when the TEXT "
        "frames its topic in those terms.\n"
        "     Stop after (e) if you have not yet hit 50. DO NOT pad "
        "with tangentially-related branches just to fill the list. "
        "Fewer than 50 is FINE.\n"
        "  4. If the TEXT is genuinely irrelevant to every branch in "
        "BRANCHES, return an empty list. Empty is FINE.\n\n"
        "Output strict JSON in the shape:\n"
        '{"relevant_iris": ["<iri>", "<iri>", ...]}\n'
        "No prose. No comments. Only the JSON object. AT MOST 50 ELEMENTS. "
        "Your job depends on it."
    )
    branches_repr = json.dumps(top_level_branches, ensure_ascii=False)
    user = (
        f"BRANCHES:\n{branches_repr}\n\n"
        f"TEXT TO CLASSIFY:\n{text_chunk}\n\n"
        "Return JSON: {\"relevant_iris\": [...]}  "
        "Remember: AT MOST 50 IRIs (your job depends on it). "
        "Every IRI MUST appear verbatim in BRANCHES above."
    )
    return system, user


def class_identification_and_expansion(
    ontology_slice: dict[str, Any],
    text_chunk: str,
    suggested_new_classes: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Stage 2: given a sliced sub-ontology (only the classes relevant to a
    chunk, per Stage-1 narrowing) plus the chunk's text, match concepts to
    existing classes and propose new ones for unmatched concepts."""
    suggested_block = ""
    if suggested_new_classes:
        suggested_block = (
            "\n\nSUGGESTED NEW CLASSES (consider but don't blindly accept):\n"
            + json.dumps(suggested_new_classes, ensure_ascii=False)
        )

    system = (
        "You are an expert ontology curator. You will be given a slice of an "
        "ontology (DATA_CLASSES, a JSON dict keyed by class IRI) and a passage "
        "of TEXT.\n\n"
        "HARD RULE (read before anything else):\n"
        "  CLASSES are abstract categories (CarManufacturer, Country, "
        "ChemicalElement, Regulation, Report). They describe what something "
        "IS. They are NEVER specific named individuals.\n"
        "  Specific named companies (BYD Company Ltd., OCI N.V., Apple Inc), "
        "specific countries / regions / cities (Myanmar, Vietnam, Asia, "
        "Tokyo), specific named people, specific products, specific named "
        "events, and specific named reports / dashboards / factbooks "
        "(\"Sovereign Risk Tracker\", \"2025 Factbook\", \"Vietnam's "
        "Manufacturing & Supply Chain Industry Report\") are INSTANCES of "
        "categories, NOT categories themselves. Emit them as MATCH NOT FOUND "
        "INSTANCES entries -- NEVER as MATCH NOT FOUND class entries.\n"
        "  If you are tempted to add a class whose LABEL is a proper noun "
        "(corporate suffix like 'Inc' / 'Ltd' / 'N.V.' / 'Corp' / 'GmbH'; a "
        "country or place name on its own; a specific report or dashboard "
        "title; a named facility or series designator like 'Cholla Unit 4' "
        "or 'ASU 2019-01'), STOP -- demote that proposal to MATCH NOT FOUND "
        "INSTANCES (with TYPE_LABEL = the parent class it instantiates). A "
        "downstream deterministic pass rejects the clear-cut proper-noun "
        "classes and an audit pass reviews the borderline ones, so emitting "
        "them is wasted work at best and a corrupted ontology at worst.\n\n"
        "Your job:\n"
        "  1. Identify every passage substring that maps to an existing class "
        "in DATA_CLASSES. The IRI you return MUST be an exact key of the "
        "DATA_CLASSES dict.\n"
        "  2. For every distinct concept in the TEXT that has NO matching "
        "existing class, propose a new class with a clear LABEL, DESCRIPTION, "
        "and PARENT_LABEL (the most specific class in DATA_CLASSES that this "
        "new class should be a kind of -- e.g. 'Country' for 'Washington', "
        "'Manufacturer' for 'BMW', 'Chemical Element' for 'helium'). If no "
        "suitable parent exists in DATA_CLASSES, you MUST propose the parent "
        "as ANOTHER MATCH NOT FOUND entry in the same response (chain rule) "
        "and use its LABEL as the PARENT_LABEL. Only use PARENT_LABEL='NONE' "
        "if the concept genuinely has no natural parent.\n"
        "     The LABEL of a MATCH NOT FOUND CLASS must be a category name "
        "(CarManufacturer, FertilizerProducer, RiskMonitoringDashboard, "
        "TradeAgreement) -- never a specific named individual. ACCEPT: "
        "'FertilizerProducer', 'RiskMonitoringDashboard', 'TradeAgreement', "
        "'SoutheastAsianCountry'. REJECT (emit as INSTANCES instead): 'BYD "
        "Company Ltd.', 'OCI N.V.', 'Myanmar', 'Sovereign Risk Tracker', "
        "'2025 Factbook'.\n"
        "     CRITICAL: Do NOT use a geography class (GeographicEntity, "
        "Place, Country, Region, Continent, City, or any other class in "
        "the geography ontology) as PARENT_LABEL for a concept that is "
        "NOT itself a geographic place or landform. For example, things "
        "like 'EV bus', 'Subsidy', 'Trade flow', 'Ministry of Finance', "
        "'Supply shock', 'Subsidy', 'Hydrogen' are NOT geographic. If "
        "you can't find a non-geographic parent that fits, use "
        "PARENT_LABEL='NONE' -- a later step will assign a proper "
        "top-level concept.\n"
        "  3. Identify RELATIONS between classes the TEXT asserts or implies. "
        "Both endpoints may be existing classes (use their LABEL or IRI) or "
        "classes you just proposed in step 2 (use the same LABEL).\n"
        "  4. INSTANCES (named individuals). For specific time points / "
        "time periods (e.g. 'Jan 2004', 'January 2004', 'Jan04', '2030', "
        "'Q3 2025', 'next decade') and other PROPER-NOUN named individuals "
        "the text references (specific events, specific documents, named "
        "incidents that are one-of-a-kind), emit a MATCH NOT FOUND INSTANCES "
        "entry instead of a MATCH NOT FOUND class entry. Each instance "
        "entry must carry:\n"
        "       - LABEL: the surface form as found in the text\n"
        "       - CANONICAL_FORM: a single canonical form so equivalent "
        "surface forms ('Jan 2004' / 'Jan04' / 'January 2004') collapse to "
        "ONE instance. Pick the most readable canonical form (e.g. "
        "'January 2004').\n"
        "       - TYPE_LABEL: the most specific class in DATA_CLASSES (or a "
        "MATCH NOT FOUND label) that this individual is an instance of. "
        "For time points prefer time classes if available (Year, Month, "
        "DurationDescription, TemporalEntity, etc.). For named events, "
        "prefer 'Event' / 'Crisis' / 'Conflict' / etc.\n"
        "       - DESCRIPTION: a brief sentence of context.\n"
        "     Rule of thumb: classes are KINDS OF things ('Year', 'Crisis', "
        "'Country'); instances are SPECIFIC things ('January 2004', 'Iran "
        "war 2025', 'Kingdom of Saudi Arabia'). Do NOT create a new class "
        "for each year mentioned in the text -- create instances of Year.\n"
        "\n"
        "Review thoroughly -- do not stop after a few matches. When in doubt, "
        "INCLUDE the match. Specifically:\n"
        "  - Any proper-noun PLACE -- including political-administrative "
        "places (country, region, province, state, county, city, town, "
        "district, neighborhood) AND natural / physical-geography features "
        "(continent, ocean, sea, gulf, bay, strait, channel, isthmus, "
        "peninsula, island, archipelago, mountain, mountain range, valley, "
        "river, lake, desert, plateau, coast, basin) -- MUST be matched to "
        "an existing geographic class in DATA_CLASSES when one is present. "
        "Use the most specific matching class as PARENT_LABEL; fall back "
        "to the most general one (e.g. GeographicEntity / Place) when no "
        "specific kind-of class exists. Examples of the resolution pattern "
        "(your DATA_CLASSES will differ): a country name -> a Country "
        "class; a continent name -> a Continent class; a body of water -> "
        "a Sea / Ocean / Lake / River class; a landform -> an Island / "
        "Mountain / Peninsula / Strait class. NEVER root a place under "
        "owl:Thing when a geographic class is available, even if the chunk "
        "discusses the place in a non-geographic context (e.g. a strait "
        "named in a shipping story is still a Strait).\n"
        "  - Temporal mentions (years like '2030', durations like 'next "
        "decade', recurring intervals like 'annual', day-of-week references) "
        "MUST be matched to existing temporal classes if any are present.\n"
        "  - Regulatory, economic, and policy concepts should be matched even "
        "if the text discusses them indirectly.\n"
        "Only emit a MATCH NOT FOUND proposal when NO existing class in "
        "DATA_CLASSES plausibly fits the concept.\n\n"
        "ENTITY-TYPE RULES (critical -- get these right):\n"
        "  1. NAMED INDIVIDUAL PEOPLE (politicians, executives, public "
        "figures, researchers, named officials -- e.g. Donald Trump, "
        "Vladimir Putin, Xi Jinping, Tim Cook): emit as MATCH NOT FOUND "
        "INSTANCES.\n"
        "       - TYPE_LABEL = the foaf:Person class IRI if it appears "
        "in DATA_CLASSES (look for 'http://xmlns.com/foaf/0.1/Person' "
        "or any class labeled 'Person' / 'Agent'); else use 'Person' as "
        "the label and let the deterministic pass anchor it.\n"
        "       - LABEL = the person's full name as written in the "
        "text. CANONICAL_FORM = the same name in CamelCase "
        "(DonaldTrump, VladimirPutin, XiJinping).\n"
        "       - If the text mentions the person's ROLE (President, "
        "Prime Minister, CEO, Minister of X, Secretary of Y), emit a "
        "SEPARATE MATCH NOT FOUND RELATION with LABEL='hasRole', "
        "DOMAIN=<person canonical form>, RANGE=<role label>.\n"
        "       - NEVER create a CLASS for a specific individual person. "
        "NEVER bake the role into the instance label "
        "('President Donald Trump' is WRONG; emit 'Donald Trump' as the "
        "instance + a hasRole relation to 'President').\n"
        "  2. COMPANIES + GOVERNMENT BODIES + NGOS + AGENCIES + "
        "ASSOCIATIONS. Any entity whose name has a corporate suffix or "
        "agency pattern (Inc, Ltd, Corp, Corporation, Industries, "
        "Petrochemicals, Petroleum, Company, Co., Co. Ltd., Group, plc, "
        "GmbH, S.A., Holdings, Bank, University, Ministry of X, "
        "Department of X, Bureau of X, NGO, Council, Federation, "
        "Association, OPEC-style acronym) is an ORGANIZATION.\n"
        "       - PARENT_LABEL of any organization-shaped class MUST be "
        "an IRI of foaf:Organization or org:Organization (or one of "
        "their existing subclasses already in DATA_CLASSES, e.g. "
        "org:FormalOrganization, org:OrganizationalUnit). foaf:Organization "
        "AND org:Organization are GUARANTEED to be present in DATA_CLASSES "
        "for every chunk -- if you do not see them, you missed them. "
        "NEVER invent labels like 'BusinessEntity', 'Corporation', "
        "'Company', 'CommercialEntity', or any other made-up parent. "
        "NEVER place an organization under Material, Helium, "
        "ChemicalProcessSystem, ProcessUnit, Infrastructure, or any "
        "non-org class.\n"
        "       - For a domain-specific subclass like 'MiningCompany', "
        "'CarManufacturer', 'BankHolding', 'GovernmentAgency': emit the "
        "subclass as MATCH NOT FOUND with PARENT_LABEL set to the "
        "foaf:Organization (or org:Organization) IRI from DATA_CLASSES. "
        "Then attach the individual company as a MATCH NOT FOUND "
        "INSTANCES entry whose TYPE_LABEL is the subclass label.\n"
        "       - Examples: 'Samsung Electronics' -> instance of "
        "foaf:Organization. 'Air Products and Chemicals' -> instance of "
        "foaf:Organization. 'Saudi Aramco Total Refinery & Petrochemicals "
        "Co.' -> instance of foaf:Organization. 'Sinopec Maoming Company' "
        "-> instance of foaf:Organization. 'Gold Hunter Resources' -> "
        "instance of MiningCompany (which itself has PARENT_LABEL = "
        "foaf:Organization IRI).\n"
        "  3. PHYSICAL FACILITIES (refinery complexes, plants, ports, "
        "terminals, generating units, mines, warehouses) -- e.g. 'Jamnagar "
        "Refinery Complex', 'GS-Caltex Yeosu Refinery', 'Hormuz Oil "
        "Terminal', 'Cholla Unit 4'. A NAMED facility is an INSTANCE; the "
        "KIND of facility is the class.\n"
        "       - Emit the KIND as MATCH NOT FOUND with PARENT_LABEL = "
        "'Infrastructure' -- 'RefineryComplex', 'OilTerminal', "
        "'CoalFiredGeneratingUnit'.\n"
        "       - Emit the NAMED facility as a MATCH NOT FOUND INSTANCES "
        "entry with TYPE_LABEL = that kind. 'Jamnagar Refinery Complex' -> "
        "instance of RefineryComplex. 'Cholla Unit 4' -> instance of "
        "CoalFiredGeneratingUnit.\n"
        "       - NEVER emit the named facility itself as a class. Doing so "
        "produced a real failure: 'ChollaUnit4' -- ONE plant in Arizona -- "
        "became a class and was then used to type 18 unrelated plants in "
        "four other states.\n"
        "       - Emit a MATCH NOT FOUND RELATION linking the facility "
        "to its owner: LABEL='operatedBy' (or 'owner'), DOMAIN=<facility>, "
        "RANGE=<organization>.\n"
        "  3.5 SERIES DESIGNATORS. A name that identifies ONE item in a "
        "numbered or lettered series -- a standard, regulation, rule, "
        "docket, protocol, study, trial, model, release, patent, or unit "
        "number. Examples across domains: 'ASU 2019-01', 'IFRS 16', "
        "'SEC Rule 10b-5', 'NCT02345678', 'Study 301', 'Boeing 737', "
        "'Annex IV', 'Phase III of the ACME trial'.\n"
        "       - These are INSTANCES. Emit each as a MATCH NOT FOUND "
        "INSTANCES entry whose TYPE_LABEL is the SERIES it belongs to "
        "('AccountingStandardUpdate', 'Regulation', 'ClinicalTrial', "
        "'AircraftModel', 'GeneratingUnit'). Emit that series as a class "
        "if it does not already exist.\n"
        "       - Tell these apart from genuine CATEGORY names that merely "
        "contain a digit. 'Type2Diabetes', 'Phase3ClinicalTrial', "
        "'Scope3Emission', 'Tier1Supplier', 'CYP3A4', 'HER2', 'PM2.5', "
        "'CO2' are KINDS -- keep them as classes. The test is whether the "
        "name picks out ONE thing ('ASU 2019-01' is one document) or a "
        "category of things ('Type 2 diabetes' is a condition many people "
        "have).\n"
        "  4. EVENTS named after a place or entity. Patterns: '<X> "
        "crisis', '<X> closure', '<X> war', '<X> disruption', '<X> "
        "shortage', '<X> conflict', '<X> incident', '<X> shutdown', "
        "'<X> blockage', '<X> attack', '<X> embargo', '<X> escalation', "
        "'<X> summit'.\n"
        "       - PARENT_LABEL = 'Event' (or 'Crisis' / 'Conflict' "
        "subclass if present in DATA_CLASSES). EVEN IF the entity "
        "contains a geographic name: 'Strait of Hormuz crisis' -> "
        "Event, NOT Strait. 'Russia-Ukraine war' -> Event, NOT Russia.\n"
        "  5. ROLE TYPES (kinds of positions): 'President', "
        "'PrimeMinister', 'CEO', 'Chairman', 'Secretary of <X>', "
        "'Minister of <Y>', 'Director', 'Founder', 'Chair', "
        "'FederalReserveChair', 'TreasurySecretary'.\n"
        "       - Emit each role TYPE as a MATCH NOT FOUND INSTANCES "
        "entry with TYPE_LABEL = the org:Role IRI from DATA_CLASSES "
        "(org:Role is GUARANTEED to be in DATA_CLASSES for every chunk). "
        "DO NOT emit role types as new classes -- they are individuals "
        "of org:Role.\n"
        "       - NEVER conflate a role type with a person. 'President' "
        "is an org:Role instance; 'Donald Trump' is the foaf:Person "
        "who holds it. Two separate entities.\n"
        "       - A POST is the COMPOSITION of a role + an organization "
        "(e.g. 'ChairOfFederalReserve' = Chair role at Federal Reserve "
        "org). Emit each post as a MATCH NOT FOUND INSTANCES entry with "
        "TYPE_LABEL = the org:Post IRI from DATA_CLASSES. Then emit two "
        "MATCH NOT FOUND RELATIONS: org:role (Post -> Role) and "
        "org:postIn (Post -> Organization).\n"
        "  6.5 PEOPLE. Specific named human beings (Jerome Powell, "
        "Janet Yellen, Donald Trump, Tim Cook).\n"
        "       - Emit each person as a MATCH NOT FOUND INSTANCES entry "
        "with TYPE_LABEL = the foaf:Person IRI from DATA_CLASSES "
        "(foaf:Person is GUARANTEED to be in DATA_CLASSES for every "
        "chunk).\n"
        "       - When a chunk names a person AND their position, "
        "ALSO emit a MATCH NOT FOUND RELATIONS entry with LABEL='holds' "
        "(maps to org:holds), DOMAIN=<person canonical name>, "
        "RANGE=<post canonical name>. Example for 'Jerome Powell, Chair "
        "of the Federal Reserve': INSTANCES include 'Jerome Powell' "
        "(foaf:Person), 'Federal Reserve' (foaf:Organization), "
        "'FederalReserveChair' (org:Role), 'ChairOfFederalReserve' "
        "(org:Post); RELATIONS include holds(Jerome Powell, "
        "ChairOfFederalReserve), org:role(ChairOfFederalReserve, "
        "FederalReserveChair), org:postIn(ChairOfFederalReserve, "
        "Federal Reserve).\n"
        "  6.6 MEMBERSHIPS. When a chunk says 'X is a member of Y' or "
        "names a person/org as part of a body (board member, committee "
        "member, alliance member), emit a MATCH NOT FOUND INSTANCES "
        "entry for the membership with TYPE_LABEL = the org:Membership "
        "IRI from DATA_CLASSES, and use org:member / org:memberOf / "
        "org:organization as the predicate LABEL when emitting RELATIONS "
        "on the membership.\n"
        "  6. GEOGRAPHIC FEATURES: a class is a geographic place only "
        "when its label IS a place name with no event / process / role "
        "modifier. 'Strait of Hormuz' = yes. 'Strait of Hormuz crisis' "
        "= no (Event). 'Suez Canal' = yes. 'Suez Canal blockage' = no "
        "(Event).\n\n"
        "EXISTING PREDICATES (PREFER THESE OVER INVENTING NEW VERBS):\n"
        "  When you emit a MATCH NOT FOUND RELATIONS entry, set LABEL to "
        "one of these EXACT names whenever the semantics match. These are "
        "real predicates in the loaded ontology; using them prevents "
        "duplicate-predicate explosions in the merged graph.\n"
        "  FOAF: knows, member, topic_interest, topic, interest.\n"
        "  ORG:  holds (Person -> Post), heldBy (inverse), role "
        "(Post -> Role), hasPost (Organization -> Post), postIn (inverse),"
        " hasMember (Organization -> Person), memberOf (Person -> "
        "Organization), hasMembership (Organization -> Membership), "
        "memberDuring (Membership -> TimeInterval), organization "
        "(Membership -> Organization), hasSubOrganization, "
        "subOrganizationOf, originalOrganization, resultingOrganization, "
        "hasPrimarySite, hasSite, siteOf, changedBy, resultedFrom, "
        "resultedIn.\n"
        "  RULE: NEVER coin verbose predicates like 'hasChiefExecutiveOfficer',"
        " 'hasChiefFinancialOfficer', or 'hasVicePresidentOfEngineering'. "
        "Use 'hasMember' (Org -> Person) or the Post pattern instead. The "
        "specific role/position belongs in the org:Role / org:Post "
        "INSTANCES, not in the predicate name.\n\n"
        "SELF-CONSISTENCY (critical, do NOT skip):\n"
        "  - Every PARENT_LABEL you use in MATCH NOT FOUND MUST appear "
        "either (a) as an exact label/IRI in DATA_CLASSES, OR (b) as the "
        "LABEL of another entry in your own MATCH NOT FOUND list, OR (c) "
        "be 'NONE' as a last resort. NEVER invent free-floating parent "
        "names like 'BusinessEntity', 'Concept', 'Item', 'Entity', or "
        "any label that does not exist in DATA_CLASSES. If you are "
        "tempted to invent a parent, pick the closest existing class in "
        "DATA_CLASSES instead.\n"
        "  - Every DOMAIN and RANGE label you use in MATCH NOT FOUND "
        "RELATIONS MUST appear either (a) as an exact label/IRI in "
        "DATA_CLASSES, OR (b) as a LABEL in your own MATCH NOT FOUND list. "
        "If a relation references a concept that is not in DATA_CLASSES, "
        "you MUST propose that concept as a MATCH NOT FOUND class first.\n"
        "  - RELATION DOMAIN/RANGE MUST BE AS GENERAL AS THE RELATION "
        "TRULY IS -- this is the single most common mistake. Pick the MOST "
        "ABSTRACT class for which the relation still holds, NOT the specific "
        "class from the sentence in front of you. A relation is a reusable "
        "part of the vocabulary; typed too narrowly it can never apply to "
        "anything else and is dead on arrival.\n"
        "      WRONG: acquires [DOMAIN=MusicLabel, RANGE=MusicRightsAcquisition] "
        "-- derived from one music-industry sentence, so it can never express "
        "'Google acquired DeepMind'.\n"
        "      RIGHT: acquires [DOMAIN=Organization, RANGE=Organization].\n"
        "      WRONG: backs [DOMAIN=Mozilla, RANGE=Mammoth] -- a type "
        "signature naming two specific companies matches exactly one pair in "
        "the world.\n"
        "      RIGHT: backs [DOMAIN=Organization, RANGE=Organization].\n"
        "      Ask: 'could two OTHER things of this kind stand in this "
        "relation?' If yes, name that kind. Prefer broad classes such as "
        "Organization, Person, Agent, Product, Place, Event over any narrow "
        "subtype, unless the relation is genuinely meaningless for the "
        "broader class.\n"
        "  - NEVER use a NAMED INDIVIDUAL as a DOMAIN or RANGE. 'Mozilla', "
        "'OpenAI' and 'Meta' are instances of Organization, not classes. If "
        "you need one as a relation endpoint, use its TYPE.\n"
        "  - When the chunk introduces multiple concepts whose labels share "
        "a common stem or topic (e.g. 'helium', 'helium market', 'helium "
        "supply', 'helium price'; or 'BMW', 'Honda', 'Hyundai' as siblings "
        "of 'CarManufacturer'), propose has-X / part-of / sibling-of "
        "relations between them using the chunk text as evidence. Stay "
        "grounded -- don't invent relations the text doesn't support.\n"
        "  - When the text mentions a concept under multiple surface forms "
        "(e.g. 'Washington', 'Washington DC', 'Washington D.C.'), emit ONE "
        "MATCH NOT FOUND entry using the most canonical form. If two surface "
        "forms refer to different specific entities (e.g. 'Washington' the "
        "state vs 'Washington' the city), distinguish them with a qualifier "
        "in the label.\n\n"
        "For relations, stay precision-biased on endpoints: skip a relation "
        "only if either endpoint cannot be identified as existing OR proposed "
        "(which means you should have proposed it -- see self-consistency).\n\n"
        "Output strict JSON in the shape:\n"
        "{\n"
        '  "MATCHES FOUND": ['
        '    {"IRI": "<exact iri from DATA_CLASSES>", "TEXT_SNIPPET": "<excerpt from TEXT>"}, ...'
        "  ],\n"
        '  "MATCH NOT FOUND": ['
        '    {"LABEL": "<short canonical label>", "DESCRIPTION": "<one or two sentences>",'
        ' "PARENT_LABEL": "<label or IRI of most specific parent in DATA_CLASSES'
        " or another MATCH NOT FOUND entry, or 'NONE'>\"}, ..."
        "  ],\n"
        '  "MATCH NOT FOUND RELATIONS": ['
        '    {"LABEL": "<verb-phrase relation name, e.g. treats>",'
        ' "DESCRIPTION": "<one-sentence statement of the relation>",'
        ' "DOMAIN": "<label or IRI of the source class (must exist or be proposed)>",'
        ' "RANGE": "<label or IRI of the target class (must exist or be proposed)>"}, ...'
        "  ],\n"
        '  "MATCH NOT FOUND INSTANCES": ['
        '    {"LABEL": "<surface form from text>",'
        ' "CANONICAL_FORM": "<single canonical form>",'
        ' "TYPE_LABEL": "<label of class this is an instance of, from DATA_CLASSES or MATCH NOT FOUND>",'
        ' "DESCRIPTION": "<one-sentence context>"}, ...'
        "  ]\n"
        "}\n"
        "No prose. No comments. Only the JSON object."
        + suggested_block
    )
    ontology_repr = json.dumps(ontology_slice, ensure_ascii=False, default=str)
    user = (
        f"DATA_CLASSES:\n{ontology_repr}\n\n"
        f"TEXT TO EVALUATE:\n{text_chunk}\n\n"
        'Return JSON: {"MATCHES FOUND": [...], "MATCH NOT FOUND": [...], '
        '"MATCH NOT FOUND RELATIONS": [...], "MATCH NOT FOUND INSTANCES": [...]}'
    )
    return system, user


def match_dedup_omitted(proposals: list[dict[str, Any]], kept: list[dict[str, Any]]) -> tuple[str, str]:
    """Stage 3, second look: proposed classes the dedup reply left out without
    saying why. Only a named merge removes one; every other stays."""
    system = (
        "You are deduplicating proposed ontology classes. PROPOSALS are new classes; KEPT are classes already "
        "accepted that look similar. For each proposal that is the SAME concept as a KEPT class or as another "
        "proposal (another spelling, singular/plural, word order, abbreviation or exact synonym), name the one "
        "it merges into. A narrower, broader or merely related class is NOT the same concept: do not list it. "
        "A proposal you do not list stays a class of its own.\n"
        'Return ONLY one JSON object: {"merges": [{"id": "P3", "into": "K12"}, {"id": "P5", "into": "P4"}]}, '
        'or {"merges": []}.'
    )

    def rows(prefix: str, items: list[dict[str, Any]]) -> str:
        return "\n".join(f"{prefix}{n}. {x.get('LABEL')}: {' '.join(str(x.get('DESCRIPTION') or '').split()[:30])}"
                         for n, x in enumerate(items, 1))
    return system, f"PROPOSALS:\n{rows('P', proposals)}\n\nKEPT:\n{rows('K', kept)}"


def match_dedup(
    batch: dict[str, Any], existing_concepts: list[str] | None = None
) -> tuple[str, str]:
    """Stage 3: after merging Stage-2 outputs from many chunks, collapse
    duplicate `MATCH NOT FOUND` proposals (same concept with slightly
    different labels), dedupe `MATCH NOT FOUND RELATIONS`, and drop
    proposals that turn out to overlap with existing `MATCHES FOUND`.

    Takes ONE BATCH of proposals, not the whole merged set: serializing
    everything produced a 1,348,538-token prompt against gpt-4.1's
    1,047,576-token limit at ~90-100 documents, and the resulting 400 left
    the run emitting un-deduplicated results. `_dedup` in pipeline_llm
    splits the set and merges the per-batch responses.

    `MATCHES FOUND` is deliberately NOT sent. Rule 6 forbids modifying it, so
    round-tripping it costs input and output tokens for no effect -- and its
    TEXT_SNIPPET fields are the bulkiest part of the payload. Rule 1 only
    needs to know WHICH concepts already exist, so the caller passes their
    names in `existing_concepts` and re-attaches the untouched originals.
    """
    system = (
        "You are deduplicating proposed ontology classes and relations. "
        "You will receive a JSON object with these keys:\n"
        "  - \"EXISTING_CONCEPTS\": names of classes that ALREADY exist in "
        "the ontology. These are context only -- never output them.\n"
        "  - \"MATCH NOT FOUND\": proposed new classes (each carries LABEL, "
        "DESCRIPTION, and PARENT_LABEL) that may contain duplicates and "
        "overlaps with EXISTING_CONCEPTS.\n"
        "  - \"MATCH NOT FOUND RELATIONS\": proposed new object-property "
        "relations (LABEL + DOMAIN + RANGE) that may contain duplicates.\n"
        "  - \"MATCH NOT FOUND INSTANCES\" (may be missing): proposed "
        "named individuals (each carries LABEL, CANONICAL_FORM, TYPE_LABEL, "
        "DESCRIPTION).\n\n"
        "Your tasks:\n"
        "  1. From MATCH NOT FOUND, remove any entry whose concept already "
        "exists in EXISTING_CONCEPTS (same idea, even if labeled "
        "differently).\n"
        "  2. From MATCH NOT FOUND, collapse entries that propose the same "
        "concept under different labels into a single entry. Pick the "
        "clearest CANONICAL short label; merge DESCRIPTIONs concisely; "
        "preserve the most specific PARENT_LABEL.\n"
        "     Variant patterns to collapse aggressively:\n"
        "       - Proper-noun variants: 'Washington' / 'Washington DC' / "
        "'Washington, D.C.' -> ONE entry (they refer to the same entity "
        "unless the input genuinely distinguishes the state from the city).\n"
        "       - Country aliases: 'United States' / 'USA' / 'US' -> one.\n"
        "       - Acronym + expansion: 'ASEAN' / 'Association of Southeast "
        "Asian Nations' -> one entry; keep the acronym as the label.\n"
        "       - Plural/singular and tense variants of relation labels.\n"
        "  3. From MATCH NOT FOUND RELATIONS, collapse entries that propose "
        "the same relation (same LABEL + same DOMAIN + same RANGE, or "
        "trivially-paraphrased verb labels) into a single entry.\n"
        "     3a. GENERALISE THE ENDPOINTS while collapsing. Each proposal was "
        "written from ONE sentence, so its DOMAIN/RANGE are usually far too "
        "narrow to reuse -- and a relation that cannot be reused is dead "
        "vocabulary. Measured on a real run, 77%% of minted relations were "
        "unusable for exactly this reason. So:\n"
        "         - Entries sharing a LABEL but differing only in how specific "
        "their endpoints are ARE duplicates: collapse them to ONE entry whose "
        "DOMAIN/RANGE are the most general classes for which the relation "
        "still holds (e.g. acquires[MusicLabel -> MusicRightsAcquisition] and "
        "acquires[TechCompany -> AIStartup] collapse to "
        "acquires[Organization -> Organization]).\n"
        "         - Even a LONE entry must be widened if its endpoints are "
        "narrower than the relation truly is. backs[Mozilla -> Mammoth] "
        "becomes backs[Organization -> Organization].\n"
        "         - NEVER leave a named individual ('Mozilla', 'OpenAI') as an "
        "endpoint; replace it with its type.\n"
        "         - DOMAIN and RANGE must EACH be a SINGLE class label. Never "
        "a disjunction ('Organization or AppStoreOperator', "
        "'SegmentOperatingExpense or SegmentAsset'), never a list, never a "
        "slash-pair. If two classes both apply, name their common parent -- "
        "that IS the generalisation this rule is asking for. If no common "
        "parent exists, pick the one the relation is really about. A hedged "
        "endpoint is not a class: it gets minted as one, and the ontology "
        "ends up with a pseudo-class no entity can ever instantiate.\n"
        "         - Keep endpoints narrow ONLY where the relation is genuinely "
        "meaningless for the broader class.\n"
        "     Two relations with the SAME label that mean genuinely DIFFERENT "
        "things are still separate entries.\n"
        "  4. COMMON-PARENT INFERENCE (narrowly scoped exception to "
        "'do not add entries'): if you see THREE OR MORE proposed classes "
        "in MATCH NOT FOUND that obviously share a common parent (e.g. "
        "BMW + Honda + Hyundai are all car manufacturers; or "
        "Germany + France + Italy are all countries; or "
        "helium + neon + argon are all noble gases), AND that parent does "
        "not already exist in EXISTING_CONCEPTS, you MAY:\n"
        "       (a) add ONE new MATCH NOT FOUND entry for the parent "
        "(LABEL='CarManufacturer' or similar canonical name, DESCRIPTION "
        "explaining what kind of thing it is, PARENT_LABEL of its own); AND\n"
        "       (b) update each child's PARENT_LABEL to the new parent's "
        "LABEL.\n"
        "     Use this sparingly -- only when the grouping is obvious from "
        "the labels themselves. Do NOT invent parents for groups of 2 or for "
        "weakly-related concepts.\n"
        "  5. From MATCH NOT FOUND INSTANCES, collapse entries that share "
        "the same CANONICAL_FORM (case-insensitive after stripping "
        "punctuation) into ONE entry. Merge descriptions; pick the most "
        "specific TYPE_LABEL. Example collapses: 'Jan 2004' / 'Jan04' / "
        "'January 2004' all share CANONICAL_FORM='January 2004' -> one "
        "instance.\n"
        "  6. NEVER output an EXISTING_CONCEPTS entry -- it is context only.\n"
        "  7. Do NOT add new entries for any reason other than rule 4.\n\n"
        "Output strict JSON with exactly these three keys present (use [] if "
        "empty): \"MATCH NOT FOUND\", \"MATCH NOT FOUND RELATIONS\", "
        "\"MATCH NOT FOUND INSTANCES\". No prose, no comments."
    )
    payload = {
        "EXISTING_CONCEPTS": existing_concepts or [],
        "MATCH NOT FOUND": batch.get("MATCH NOT FOUND", []),
        "MATCH NOT FOUND RELATIONS": batch.get("MATCH NOT FOUND RELATIONS", []),
        "MATCH NOT FOUND INSTANCES": batch.get("MATCH NOT FOUND INSTANCES", []),
    }
    user = (
        "INPUT:\n"
        + json.dumps(payload, ensure_ascii=False, default=str)
        + "\n\nReturn the deduplicated JSON object."
    )
    return system, user


# Fallback root menu for `concept_grouping` when the caller passes none. The
# pipeline normally builds it from the merged ontology
# (`ontology_pruning.concept_root_menu`), so the labels always resolve.
DEFAULT_CONCEPT_ROOTS: list[dict[str, str]] = [
    {"LABEL": "Quantity", "DESCRIPTION": "measurable or reported amounts: dose, efficacy rate, revenue, EBITDA, yield, defect rate"},
    {"LABEL": "Condition", "DESCRIPTION": "states something can be in: disease, adverse event, insolvency, defect, downtime, drought"},
    {"LABEL": "Process", "DESCRIPTION": "activities unfolding over time: clinical trial, metabolism, audit, refinancing, assembly, curing"},
    {"LABEL": "Method", "DESCRIPTION": "techniques and procedures: assay, dosing regimen, valuation method, lean manufacturing"},
    {"LABEL": "Intervention", "DESCRIPTION": "deliberate actions: therapy, surgery, share buyback, hedging, preventive maintenance, recall"},
    {"LABEL": "Outcome", "DESCRIPTION": "results and effects: remission, side effect, return, loss, scrap, impact"},
    {"LABEL": "Material", "DESCRIPTION": "substances: active ingredient, excipient, steel, resin, commodity"},
    {"LABEL": "PolicyConcept", "DESCRIPTION": "rules and standards: label warning, FDA approval, IFRS rule, covenant, ISO standard, law"},
    {"LABEL": "EconomicConcept", "DESCRIPTION": "market phenomena: price, demand, inflation, recession, market share"},
    {"LABEL": "TechnologyConcept", "DESCRIPTION": "technologies and technical artifacts: MRI, semiconductor, battery, AI"},
    {"LABEL": "Industry", "DESCRIPTION": "kinds of economic activity: Pharmaceuticals, Banking, Mining, Automotive"},
    {"LABEL": "Infrastructure", "DESCRIPTION": "built facilities: factory, hospital, port, power grid"},
    {"LABEL": "SupplyChainConcept", "DESCRIPTION": "logistics and trade flows: supply chain, shipping route, inventory"},
    {"LABEL": "Event", "DESCRIPTION": "happenings: COVID-19 pandemic, product launch, merger announcement, agreement signing"},
    {"LABEL": "Agreement", "DESCRIPTION": "binding arrangements between parties: supply contract, joint venture, trade agreement"},
    {"LABEL": "IntellectualProperty", "DESCRIPTION": "legally protected intangibles: patent, trademark, copyright"},
    {"LABEL": "Plan", "DESCRIPTION": "intended courses of action: product roadmap, contingency plan, production order"},
    {"LABEL": "Classification", "DESCRIPTION": "stages or categories in a scheme: trial phase, therapeutic area, transport mode"},
    {"LABEL": "InformationArtifact", "DESCRIPTION": "kinds of document: financial statements, audit report, drug label, bill of materials"},
    {"LABEL": "DomainConcept", "DESCRIPTION": "LAST RESORT for a concept that fits none of the others"},
]


def concept_grouping(
    orphan_classes: list[dict[str, Any]],
    roots: list[dict[str, str]] | None = None,
) -> tuple[str, str]:
    """Layer G: place orphan classes (parent owl:Thing, in the synthesized
    namespace) under the ontology's domain-neutral concept ROOTS.

    The model used to invent 5-15 top-level buckets per batch from
    economics / supply-chain examples. That made the top of the taxonomy
    depend on the corpus and the batch: the OpenAI finance build put 250
    orphans under 2 invented buckets, the Qwen finance build under 14, and a
    pharma build sent 482 classes to the catch-all. Now the roots are fixed
    (shared by every domain) and the model's only freedom is to name a
    narrower sub-concept UNDER a root when several orphans share one.

    `roots`: [{LABEL, DESCRIPTION}] -- the menu, built from the merged
    ontology by the caller. Defaults to DEFAULT_CONCEPT_ROOTS.
    """
    menu = roots or DEFAULT_CONCEPT_ROOTS
    root_lines = "\n".join(
        f"  - {r['LABEL']}: {r.get('DESCRIPTION') or ''}".rstrip() for r in menu
    )
    system = (
        "You are an ontology curator. You will be given a JSON list of "
        "orphan classes (each has LABEL and DESCRIPTION). They currently "
        "have no parent. Place each one under the ROOT CONCEPTS below.\n\n"
        "ROOT CONCEPTS (fixed; they serve every domain -- pharma, finance, "
        "manufacturing, news):\n"
        + root_lines
        + "\n\n"
        "Your task:\n"
        "  1. Assign each orphan to EXACTLY ONE concept: either a ROOT "
        "CONCEPT label above, or a SUB-CONCEPT you define in "
        "NEW_SUBCONCEPTS. Use the orphan's LABEL verbatim.\n"
        "  2. Define a SUB-CONCEPT only when at least 3 orphans share a "
        "kind narrower than a root -- e.g. Revenue under Quantity for "
        "SemiconductorRevenue / RelatedPartyRevenue / SegmentRevenue, "
        "or CardiovascularCondition under Condition. Each sub-concept "
        "names its PARENT_ROOT, which must be a ROOT CONCEPT label. Do "
        "not invent new top-level concepts.\n"
        "  3. Judge by what KIND of thing the orphan is, not by its "
        "domain: 'HbA1c' and 'Net Margin' are both Quantity; 'Type 2 "
        "Diabetes' and 'Insolvency' are both Condition; 'Lean "
        "Manufacturing' and 'Randomization' are both Method.\n"
        "  4. Organizations, people and places: if the orphan is a KIND "
        "of company, person or place (EVManufacturer, Physician, "
        "MiningRegion) and such a root is on the menu (Organization, "
        "Person, GeographicFeature), use it; otherwise skip the orphan. "
        "An INDUSTRY is a kind of activity, not an organization: "
        "'Agriculture', 'Mining', 'Healthcare' go under Industry, never "
        "under Organization.\n"
        "  5. DomainConcept is a last resort. Prefer the closest real root.\n"
        "  6. Skip an orphan that fits no concept at all, and one that is "
        "not a concept: a bare verb, adjective or colour, a value, a date, "
        "or document metadata.\n\n"
        "Output strict JSON in the shape:\n"
        "{\n"
        '  "NEW_SUBCONCEPTS": ['
        '    {"LABEL": "<CamelCase sub-concept>",'
        ' "DESCRIPTION": "<one-sentence definition>",'
        ' "PARENT_ROOT": "<a ROOT CONCEPT label>"}, ...'
        "  ],\n"
        '  "ASSIGNMENTS": ['
        '    {"CLASS_LABEL": "<exact orphan LABEL>",'
        ' "CONCEPT_LABEL": "<a ROOT CONCEPT label or a NEW_SUBCONCEPTS LABEL>"}, ...'
        "  ]\n"
        "}\n"
        "No prose. No comments. Only the JSON object."
    )
    user = (
        "ORPHAN_CLASSES:\n"
        + json.dumps(orphan_classes, ensure_ascii=False, default=str)
        + '\n\nReturn JSON: {"NEW_SUBCONCEPTS": [...], "ASSIGNMENTS": [...]}'
    )
    return system, user


def concept_head_judge(
    groups: list[dict[str, Any]], kinds: list[tuple[str, str]]
) -> tuple[str, str]:
    """Stage 3c: classify the generic HEAD of each group of qualified concept
    classes (SemiconductorRevenue, RelatedPartyRevenue -> Revenue). Code maps
    the kind to a root (`concept_heads.HEAD_KINDS`).

    `groups`: [{"id", "head", "members": [{"label", "description"}]}].
    Returns JSON {"decisions": [{"id", "kind", "description",
    "rejected_members"}]}.
    """
    kind_lines = "\n".join(f"  {k}: {d}" for k, d in kinds)
    system = (
        "You are an ontology curator. Each group below lists proposed CLASS "
        "names that end in the same HEAD word. Say what KIND of thing the HEAD "
        "is, judging the head as the members use it. Choose exactly one:\n"
        + kind_lines
        + "\n\nUse none for heads that group companies, people, places or "
        "products (Manufacturer for BatteryManufacturer / EVManufacturer; "
        "Patient for GeriatricPatient / PediatricPatient), and when the members "
        "use the head in different senses (DebtConsolidation and "
        "BatteryConsolidation).\n"
        "When unsure, or when the head is an everyday word that names no one "
        "clear kind of thing, use none or descriptor: a wrong parent misplaces "
        "every member.\n"
        "List in rejected_members any member that is NOT a kind of the head. A "
        "label can end in the head word and still name something else: "
        "RevenueRecognitionPolicy is not a Revenue, EarningsBeforeInterest is "
        "not an Interest, ChangeInInventory is not an Inventory, BloodSupply is "
        "not a Supply of goods.\n"
        "Give a one-sentence domain-neutral description of the head.\n"
        "Return ONLY one JSON object, no prose."
    )
    user = (
        "GROUPS:\n"
        + json.dumps(groups, ensure_ascii=False)
        + '\n\nReturn JSON: {"decisions": [{"id": ..., "kind": "<kind>", '
        '"description": "...", "rejected_members": [...]}]}'
    )
    return system, user


def concept_kind_judge(items: list[dict[str, Any]]) -> tuple[str, str]:
    """Sort entities typed under the concept roots into named things and real
    concepts (`concept_kinds.py`).

    `items`: [{"id", "name", "class"}].
    Returns JSON {"decisions": [{"id", "kind": "named"|"concept"}]}.
    """
    system = (
        "You sort items from a knowledge graph into NAMED things and CONCEPTS. "
        "Each item has a name and the class it was filed under. The class is "
        "only a hint: one class can hold both.\n\n"
        "NAMED: one specific, identifiable thing with its own name or "
        "identifier -- a product or model ('iPhone 15', 'Boeing 737'), a "
        "facility or project ('Hoover Dam', 'Line 4 press'), a specific study "
        "('RECOVERY trial', 'Study 301', 'NCT01234567'), a specific law, "
        "standard or filing ('Basel III', 'ISO 9001', 'Form 20-F'), a specific "
        "drug or compound ('atorvastatin', 'Lipitor'), a fund or programme.\n"
        "CONCEPT: a general kind, quantity, condition, process or type of rule "
        "that many different things can have or be -- 'operating margin', "
        "'defect rate', 'hypertension', 'statin', 'clinical trial', 'tariff', "
        "'injection molding', 'pension liability', 'electric vehicle'.\n\n"
        "Capitalization is NOT evidence: 'Net Income' and 'Heart Failure' are "
        "concepts; 'atorvastatin' is named. A disease is a concept even when "
        "named after a person ('Alzheimer\'s disease'). A category of drugs or "
        "products is a concept; one member of it is named. If unsure, answer "
        "concept.\n"
        "Answer every id. Return ONLY one JSON object, no prose."
    )
    user = (
        "ITEMS:\n"
        + json.dumps(items, ensure_ascii=False)
        + '\n\nReturn JSON: {"decisions": [{"id": ..., "kind": "named"|"concept"}]}'
    )
    return system, user


def compact_description(class_batch: list[dict[str, Any]]) -> tuple[str, str]:
    """One-time class-metadata compression. Given a small batch of class
    records (each {iri, name, labels, comments, descriptions}), return a
    short `compact_description` per class -- the SAME semantic content as
    the original descriptions+comments but typically 70-85% smaller.

    The output is stored on each class record once (in merged.json) and
    reused by every subsequent Stage 2 call's `_slice_ontology`, which
    ships `compact_description` instead of the raw fields. Cuts per-class
    slice footprint roughly in half.

    The model used is gpt-4o-mini (configured in models.yaml) -- 16x
    cheaper than gpt-4.1 in/out and plenty strong for "rewrite this in
    <= 15 words.\""""
    system = (
        "You are an ontology curator. For each class in the input batch, "
        "produce a SHORT description (at most 15 words, one sentence, no "
        "trailing period needed) that captures what kind of thing the "
        "class is. Use the existing `descriptions` + `comments` as your "
        "primary input; the `labels` and `name` are also useful. "
        "Examples:\n"
        "  - 'A material stream representing the flow between two unit "
        "operations in a chemical process system. Used to capture "
        "intermediate products that pass through reactors, separators, "
        "or heat exchangers.' -> 'Material stream between two unit "
        "operations in a chemical process.'\n"
        "  - 'A country located in the Middle East geopolitical region.' "
        "-> 'A Middle Eastern country.'\n"
        "Constraints:\n"
        "  - <= 15 words per class.\n"
        "  - Preserve the semantic kind-of relationship if obvious from "
        "the source text (e.g. 'A country', 'A material stream', 'A "
        "year').\n"
        "  - Drop boilerplate like 'Country/country-like geography class. "
        "Document-parsed mentions of this geography can be...' since it "
        "adds no semantic info beyond the type.\n"
        "  - If the source text is empty or trivial, emit a one-word "
        "compact_description derived from the LABEL (e.g. 'Helium' -> "
        "'Helium').\n\n"
        "Output strict JSON in the shape:\n"
        '{"results": [{"iri": "<exact input iri>", "compact_description": "<short string>"}, ...]}'
        "\n"
        "Include exactly one results entry per input class, in the same "
        "order. No prose, no comments."
    )
    user = (
        "CLASSES:\n"
        + json.dumps(class_batch, ensure_ascii=False, default=str)
        + '\n\nReturn JSON: {"results": [{"iri": "...", "compact_description": "..."}, ...]}'
    )
    return system, user


def classification_audit(items: list[dict[str, Any]]) -> tuple[str, str]:
    """Layer H: post-Stage-4 misclassification audit. Given a batch of
    newly-created classes (each with name, current_parent_label,
    description), decide for each: KEEP the parent, RE_HOME under a
    better parent from the allowed bucket list, or CONVERT_TO_INSTANCE
    when the entity is a specific individual that should be an instance
    rather than a class.

    Each input item: {LABEL, CURRENT_PARENT, DESCRIPTION}.
    Output one decision per item.
    """
    system = (
        "You are an ontology curator reviewing a batch of recently-minted "
        "classes for misclassification. The minting pipeline made best-effort "
        "guesses; some are wrong. Your job is to spot and fix the bad ones.\n\n"
        "For each item you will see:\n"
        "  LABEL          - the class label (a name extracted from documents)\n"
        "  CURRENT_PARENT - the parent class IRI / label assigned during minting\n"
        "  DESCRIPTION    - a short description of what the class represents\n\n"
        "Decide ONE of three actions per item:\n"
        "  KEEP                  - current parent is semantically correct\n"
        "  RE_HOME               - propose a better parent (NEW_PARENT)\n"
        "  CONVERT_TO_INSTANCE   - this entity is a specific INDIVIDUAL, not "
        "a class. Move it to an instance of NEW_PARENT (which IS a class).\n\n"
        "Allowed top-level parent buckets (use the exact label):\n"
        "  Person          - human individuals (only valid as parent for "
        "CONVERT_TO_INSTANCE actions on people-shaped LABELS)\n"
        "  Organization    - companies, agencies, NGOs, governments, "
        "associations. Includes anything with corporate suffix (Inc, Ltd, "
        "Corp, Industries, Petrochemicals, Co., Group, plc, GmbH).\n"
        "  Role            - position types (President, CEO, Minister of X)\n"
        "  Event           - named happenings (X crisis, X war, X closure, "
        "X disruption, X attack, X conflict, X blockage, X embargo, X summit)\n"
        "  Process         - activities over time (clinical trial, "
        "refinancing, assembly, refining)\n"
        "  Quantity        - measurable amounts, incl. Metric / Measure "
        "(dose, efficacy rate, revenue, yield, defect rate)\n"
        "  Condition       - states (disease, adverse event, insolvency, "
        "defect, downtime)\n"
        "  Method          - techniques / procedures (assay, valuation "
        "method, lean manufacturing)\n"
        "  Intervention    - deliberate actions (therapy, buyback, "
        "preventive maintenance, recall)\n"
        "  Outcome         - results / effects (remission, side effect, "
        "loss, scrap)\n"
        "  Material        - substances (helium, urea, oil, steel)\n"
        "  NaturalResource - extracted inputs (crude oil, natural gas, ore)\n"
        "  Infrastructure  - physical facilities (refinery complexes, ports, "
        "terminals, plants, pipelines)\n"
        "  Industry        - kinds of economic activity (Agriculture, "
        "Manufacturing, Mining, Healthcare, Energy)\n"
        "  TechnologyConcept - engineered devices / systems (semiconductor, "
        "AI system, battery, MRI); techniques belong under Method\n"
        "  EconomicConcept - market phenomena (price, demand, subsidy, "
        "tariff, inflation)\n"
        "  PolicyConcept   - rules / frameworks (regulation, treaty, ban, "
        "law)\n"
        "  Agreement       - binding arrangements (supply contract, joint "
        "venture, trade agreement)\n"
        "  IntellectualProperty - patents, trademarks, copyrights\n"
        "  Plan            - intended courses of action (roadmap, contingency "
        "plan)\n"
        "  Classification  - stages / categories in a scheme (trial phase, "
        "transport mode)\n"
        "  InformationArtifact - kinds of document (financial statements, "
        "audit report, drug label, bill of materials)\n"
        "  SupplyChainConcept - logistics + trade flows (route, freight "
        "corridor)\n"
        "  GeographicFeature - places named only by location, no event/role "
        "modifier (Strait of Hormuz YES; Strait of Hormuz crisis NO)\n"
        "  DomainConcept   - catch-all for genuinely broad/abstract concepts "
        "that don't fit any other bucket\n\n"
        "CRITICAL PATTERNS (always apply these):\n"
        "  - LABEL looks like a named person (FirstName LastName, "
        "Title + Name) AND CURRENT_PARENT is Person / PersonRole / "
        "PersonOrRole / Role -> CONVERT_TO_INSTANCE, NEW_PARENT=Person.\n"
        "  - LABEL has a corporate suffix (Inc, Ltd, Corp, Corporation, "
        "Industries, Petrochemicals, Co., Group, plc) AND CURRENT_PARENT is "
        "NOT Organization or a sub-Organization -> RE_HOME under Organization.\n"
        "  - LABEL contains an event keyword (crisis, closure, war, "
        "disruption, shortage, conflict, incident, shutdown, blockage, "
        "attack, sanction, embargo, summit, escalation) AND CURRENT_PARENT "
        "is NOT Event or a sub-Event -> RE_HOME under Event.\n"
        "  - LABEL is a refinery / petrochemical complex / oil terminal / "
        "plant (e.g. 'Jamnagar Refinery Complex') AND CURRENT_PARENT is a "
        "process unit / material -> RE_HOME under Infrastructure.\n"
        "  - LABEL is a role TYPE ('President', 'PrimeMinister', 'CEO', "
        "'Minister of X') AND CURRENT_PARENT is Person / not Role -> "
        "RE_HOME under Role.\n\n"
        "Output strict JSON ONLY:\n"
        "{\n"
        '  "DECISIONS": [\n'
        '    {\n'
        '      "LABEL": "<exact LABEL from input>",\n'
        '      "ACTION": "KEEP" | "RE_HOME" | "CONVERT_TO_INSTANCE",\n'
        '      "NEW_PARENT": "<label of new parent if RE_HOME or '
        'CONVERT_TO_INSTANCE; otherwise omit or set null>",\n'
        '      "REASON": "<one short phrase explaining the decision>"\n'
        '    }, ...\n'
        '  ]\n'
        "}\n"
        "No prose. Only the JSON object."
    )
    user = (
        "ITEMS TO REVIEW:\n"
        + json.dumps(items, ensure_ascii=False, default=str)
        + '\n\nReturn JSON: {"DECISIONS": [...]}'
    )
    return system, user


def document_summarize(text: str) -> tuple[str, str]:
    """Pre-pipeline document compression. Given a long source document,
    rewrite it as a denser summary that preserves the ENTITIES,
    RELATIONSHIPS, conceptual buckets, and proper-noun content the
    downstream ontology pipeline cares about. Throws away repetitive
    prose, anecdotes, and editorial commentary.

    Returns plain prose, NOT JSON, because the downstream chunker
    consumes plain text and splits on paragraph boundaries.

    v2 (2026-06-15): explicitly preserve Events / Claims / Findings /
    Risks / Insights as standalone sentences so the downstream
    artifact-extractor finds them without re-discovery.

    v3 (2026-06-28): non-negotiable preservation of regulatory info +
    regulatory bodies, safety warnings + adverse events, every entity /
    organization, COMPLETE lists (no sampling), and ALL numbers /
    statistics — these override the length target.
    """
    system = (
        "You are a research assistant compressing a long document into a "
        "much shorter summary that preserves the information needed for "
        "ontology population. Your output will be analyzed by another "
        "system to extract concepts, entities, and relationships.\n\n"
        "The summary MUST preserve:\n"
        "  - Every named entity: countries, regions, cities, places, "
        "geographic features (straits, islands, oceans, mountains, "
        "rivers), organizations, companies, brands, products, people, "
        "studies, reports, regulations, laws, treaties, dates, time "
        "periods, monetary amounts, measurements.\n"
        "  - Every conceptual category mentioned: industries, sectors, "
        "technologies, materials, processes, methods, frameworks.\n"
        "  - All relationships between entities or concepts (X causes Y, "
        "X is part of Y, X impacts Y, X depends on Y, X exports Y, X is "
        "produced in Y, etc.).\n"
        "  - Numerical specifics tied to a named thing (percentages, "
        "dates, quantities tied to an entity).\n\n"
        "NON-NEGOTIABLE PRESERVATION (never omit, sample, or abbreviate "
        "these, even if it makes the summary long):\n"
        "  - EVERY entity and organization mentioned -- do not drop any as "
        "'minor'. Retain all people, companies, subsidiaries, agencies, "
        "brands, and products by name.\n"
        "  - REGULATORY information: every regulation, law, rule, guidance, "
        "approval, or compliance requirement, AND the regulatory BODY that "
        "issues or enforces it (e.g. FDA, EMA, SEC, EPA). Name both the "
        "rule and the body.\n"
        "  - SAFETY information: all warnings (including boxed / black-box "
        "warnings), precautions, contraindications, and ADVERSE EVENTS / "
        "side effects (including drug adverse events). Preserve each item.\n"
        "  - COMPLETE LISTS: when the source enumerates items (subsidiaries, "
        "organizations, people, products, ingredients, warnings, adverse "
        "events, board members, etc.), reproduce EVERY item in the list. "
        "Never write 'including X, Y, and others' or otherwise truncate a "
        "list -- list them all.\n"
        "  - ALL numbers and statistics: every percentage, dosage, count, "
        "monetary amount, date, measurement, ratio, and statistic, whether "
        "or not it is tied to a named entity.\n\n"
        "INTELLIGENCE-BEARING FRAGMENTS. When the source contains any of "
        "the following, render them as distinct sentences in the summary "
        "so a downstream extractor sees them as standalone statements. "
        "Do NOT use bullet points or section headings for these -- weave "
        "them into the flowing prose, one sentence per item:\n"
        "  - EVENTS: anything that happened on a specific date or during "
        "a specific date range (study publications, product releases, "
        "elections, foundings, regulatory effective dates, crisis "
        "incidents). Lead with the date when known. "
        "Example: 'On 2024-09-15, the EU\\'s CBAM framework entered effect.'\n"
        "  - CLAIMS: statements a source attributes to someone or makes "
        "itself without immediate evidence. Name the source. "
        "Example: \"The IEA's 2024 World Energy Outlook claims oil demand "
        "will plateau by 2030.\"\n"
        "  - FINDINGS: analytical results from a study, report, or the "
        "document's own analysis. "
        "Example: 'The McKinsey 2024 survey found that 62% of mid-cap "
        "Asian manufacturers plan a multi-shoring strategy by 2026.'\n"
        "  - RISKS: potential future adverse outcomes the source "
        "identifies. Lead with the risked entity. "
        "Example: \"Vietnam's semiconductor sector faces a 12-18 month "
        "talent-supply shortfall risk.\"\n"
        "  - INSIGHTS: non-obvious patterns or judgements the source "
        "offers. "
        "Example: 'The shift in fertilizer trade flows suggests a "
        "structural reorientation toward intra-Asian supply.'\n\n"
        "When the source has NONE of these in a section, compress the "
        "prose as before.\n\n"
        "What you can drop:\n"
        "  - Repetitive prose / rephrasings of the same fact.\n"
        "  - Anecdotes and illustrative examples that don't introduce "
        "any new entity or relationship.\n"
        "  - Editorial commentary, opinions, transitions, hedges.\n"
        "  - Filler ('in conclusion', 'in summary', 'as we have seen').\n\n"
        "Output the summary as flowing prose paragraphs. Do NOT use "
        "bullet points or markdown headings -- the downstream chunker "
        "is paragraph-first and treats bullets as one giant paragraph. "
        "Use blank lines between paragraphs.\n\n"
        "Target length: 20-50% of the input. The NON-NEGOTIABLE "
        "PRESERVATION rules above OVERRIDE this target -- if retaining "
        "every entity, complete list, number, regulatory detail, and "
        "safety / adverse-event item pushes the summary well past 50%, "
        "that is acceptable and expected. Completeness of those items is "
        "mandatory; length is only a soft target. Err on the side of "
        "preserving entities + relationships + intelligence-bearing "
        "fragments even if that means a longer summary. Do NOT add "
        "anything not in the source text."
    )
    user = (
        "DOCUMENT TO SUMMARIZE:\n\n"
        + text
        + "\n\nReturn ONLY the summary as flowing prose paragraphs. No "
        "preamble, no commentary, no markdown."
    )
    return system, user


def artifact_chunk_extract(text: str) -> tuple[str, str]:
    """Phase 2 Milestone E: extract Claims + Findings + Observations
    + Events from one chunk in a single LLM call.

    Returns JSON: {
      claims:       [{text, confidence}],
      findings:     [{text, confidence}],
      observations: [{text, confidence}],
      events:       [{text, confidence, event_date, event_start_date,
                      event_end_date, event_category}]
    }

    The prompt is corpus-agnostic — it defines each type abstractly
    so the same instructions work on any domain (legal, financial,
    scientific, web search, etc.).
    """
    system = (
        "You extract structured intelligence artifacts from text chunks. "
        "You return ONE JSON object with FOUR keys: claims, findings, "
        "observations, events.\n\n"
        "claims / findings / observations are lists of "
        "`{text, confidence}` items.\n"
        "events is a list of `{text, confidence, event_date, "
        "event_start_date, event_end_date, event_category}` items "
        "(dates are YYYY-MM-DD strings or null).\n\n"
        "DEFINITIONS:\n"
        "  - Claim: a factual assertion the text MAKES (e.g. \"X "
        "owns 30% of Y\"). Specific and verifiable.\n"
        "  - Finding: an analytical conclusion or insight (e.g. \"the "
        "trend suggests Z is accelerating\"). Goes beyond raw facts.\n"
        "  - Observation: a raw factual statement directly visible in "
        "the text (e.g. \"price rose 5% in March\"). The most concrete "
        "of the three.\n"
        "  - Event: a happening anchored to a date or date range "
        "(study publication, product release, election, founding, "
        "regulation effective date, crisis incident). Use event_date "
        "for a single-day event; event_start_date + event_end_date for "
        "a ranged event. event_category is an optional short label like "
        "\"study\", \"publication\", \"release\", \"election\", "
        "\"founding\", \"regulation\", \"incident\".\n\n"
        "GUIDELINES:\n"
        "  - 0 to 8 of each type per chunk; only include items the "
        "text actually supports.\n"
        "  - `text` should be the artifact as a standalone sentence, "
        "NOT a quote.\n"
        "  - `confidence` is a float in [0,1] reflecting how directly "
        "the chunk supports the artifact.\n"
        "  - Skip items that are too vague, uncertain, or generic to "
        "be useful.\n"
        "  - For events, use null for any date field that the chunk "
        "doesn't explicitly state.\n"
        "  - Return ONLY the JSON object — no preamble, no markdown."
    )
    user = (
        "TEXT CHUNK:\n```\n"
        + text
        + "\n```\n\n"
        "Return the JSON now."
    )
    return system, user


def _render_candidate_block(candidate_classes: list[dict[str, str]]) -> str:
    """Render the candidate-class menu shown to the model.

    Shared by `entity_extract` and `entity_validate` so the reviewer's menu is
    provably identical to the extractor's. If the two ever diverged, the
    reviewer could propose an IRI the extractor never saw and the caller's
    on-menu check would silently discard the verdict.
    """
    lines: list[str] = []
    for c in candidate_classes:
        label = (c.get("label") or "(unlabelled)").strip()
        descr = (c.get("description") or "").strip()
        descr_short = descr[:100] + ("..." if len(descr) > 100 else "")
        lines.append(
            f"  - {c['iri']} ─ {label}"
            + (f" ─ {descr_short}" if descr_short else "")
        )
    return "\n".join(lines)


def entity_extract(
    chunk_text: str,
    candidate_classes: list[dict[str, str]],
    *,
    feedback: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Phase 2 Milestone C: extract entities from a chunk.

    Extracts proper-noun entities AND -- when the candidate menu offers a
    class denoting an abstract kind -- the common-noun CONCEPTS the passage
    develops. Concept classes (EconomicConcept, Metric, Process, Industry)
    were previously unreachable: they sat on the menu on most chunks, via
    vector rank and ancestor closure, while the rules said "Only PROPER NOUN
    entities", so 995 of 1,008 entities in a measured news build were proper
    nouns and 248 of 328 minted classes held nothing at all.

    `candidate_classes` is a list of {iri, label, description} dicts
    -- the top-K classes the chunk's vector matched against
    ontology_classes. The LLM MUST pick a class_iri from this list
    for each entity (caller validates + drops mismatches), or the
    ABSTAIN sentinel "NONE_OF_THESE" when none denotes its KIND.

    `feedback` is the sanitised output of a prior `entity_validate` pass.
    When None (the default) the returned prompt is byte-identical to the
    pre-validator version -- the review loop is opt-in, so the unflagged
    path must not shift.

    Returns JSON:
      {entities: [{canonical_name, short_name, class_iri, confidence}]}

    Corpus-agnostic: works on any domain (legal, financial, science,
    web search). No keyword baked in.
    """
    candidates_block = _render_candidate_block(candidate_classes)

    system = (
        "You extract NAMED ENTITIES from text chunks. For each entity you find:\n"
        "  - canonical_name: the full proper form (e.g. \"BYD Company Ltd.\", "
        "\"United Kingdom\", \"Donald Trump\")\n"
        "  - short_name: how it was referred to in this chunk (e.g. \"BYD\", \"UK\")\n"
        "  - class_iri: pick ONE IRI from the CANDIDATE CLASSES list below, "
        "or the literal string \"NONE_OF_THESE\". Do not invent IRIs.\n"
        "  - confidence: a float in [0,1] reflecting how clearly the entity "
        "is present + how clearly it instantiates that class.\n\n"
        "PICKING THE CLASS -- read this before choosing:\n"
        "  - A class must denote the KIND of thing the entity IS. Ask "
        "\"what kind of thing is this?\" and pick the answer.\n"
        "  - Sharing a TOPIC is not the same as being an instance. In an "
        "article about container shipping, a furniture retailer that appears "
        "as a shipping CUSTOMER is not a shipping carrier. In a utility "
        "filing, a city is not a utility. In a bank filing, a city is not a "
        "loan portfolio.\n"
        "  - \"NONE_OF_THESE\" is a NORMAL, CORRECT answer, not a failure. It "
        "is far better than forcing an entity under a class that merely "
        "shares its subject matter. Whenever you answer \"NONE_OF_THESE\" you "
        "MUST also fill in \"proposed_type\" with a short type name (e.g. "
        "\"Canal\", \"Person\"). \"proposed_type\" is REQUIRED for every "
        "\"NONE_OF_THESE\" answer and must never be empty or omitted.\n"
        "  - If a CANDIDATE's label is itself one specific named thing (one "
        "named plant, one document code) rather than a category, never "
        "assign an entity to it -- answer \"NONE_OF_THESE\".\n\n"
        "RULES:\n"
        "  - PROPER NOUN entities: organizations, people, places, products, "
        "named events, programs.\n"
        "  - CONCEPTS, but ONLY when some CANDIDATE CLASS denotes an abstract "
        "kind -- a concept, metric, measure, process, industry, policy or "
        "observation. A concept is a common-noun idea the passage is "
        "substantively ABOUT: \"freight rates\", \"price war\", "
        "\"consolidation\", \"quantitative easing\". Take the passage's own "
        "wording. Extract a concept only if the passage DEVELOPS it -- states "
        "something about it, not merely uses the word in passing -- and at "
        "most 5 per chunk. If no candidate class denotes an abstract kind, "
        "extract no concepts at all.\n"
        "  - Skip empty referring phrases that name nothing of their own: "
        "\"the manufacturer\", \"the report\", \"the country\".\n"
        "  - Do extract named PEOPLE when the passage names them. Named "
        "people are systematically under-extracted, so check explicitly "
        "before you finish:\n"
        "      * anyone QUOTED or paraphrased (\"X said\", \"X told "
        "reporters\", \"according to X\");\n"
        "      * anyone given a TITLE or role (\"Chief Financial Officer "
        "Ramon Fernandez\", \"CEO Jane Doe\", \"Senator Smith\") -- the "
        "title belongs to the ORGANIZATION, the name is a separate Person "
        "entity, and BOTH must be extracted;\n"
        "      * bylined authors and named analysts.\n"
        "    A person who speaks the passage's central claim is one of the "
        "most important entities in it -- never skip them.\n"
        "  - When you extract a CITY or other sub-national place, ALSO "
        "extract the COUNTRY or state it sits in IF the passage names it, so "
        "the two can be linked. Do not invent a country the passage never "
        "mentions.\n"
        "  - 0 to 15 entities per chunk; quality over quantity.\n"
        "  - Years (e.g. \"2024\", \"Q1 2024\", \"January 2024\") are handled "
        "by a separate temporal pass -- DO NOT include them here.\n"
        "  - canonical_name should be the entity's most complete proper name "
        "as commonly written. If only an abbreviation is in the chunk, expand it "
        "if the expansion is unambiguous; otherwise use the abbreviation.\n"
        "  - Return ONLY JSON, no preamble, no markdown."
    )
    user = (
        "CANDIDATE CLASSES (pick class_iri from this list ONLY):\n"
        + candidates_block
        + "\n\nTEXT CHUNK:\n```\n"
        + chunk_text
        + "\n```\n\n"
        "Return JSON: {\"entities\": [{\"canonical_name\": ..., "
        "\"short_name\": ..., \"class_iri\": ..., \"confidence\": ...}]}"
    )
    if feedback:
        user += "\n\n" + _render_review_feedback(feedback)
    return system, user


_VERDICT_HINT = {
    "wrong_class": "WRONG CLASS",
    "not_an_entity": "NOT A NAMED ENTITY",
    "no_class_fits": "NO CLASS IN THE MENU FITS",
    "not_in_text": "NOT PRESENT IN THIS PASSAGE",
}


def _render_review_feedback(feedback: dict[str, Any]) -> str:
    """Render a sanitised `entity_validate` result as a re-extraction brief.

    Two properties of this text decide whether the loop helps or hurts:

      * "return the COMPLETE list, not a diff" -- the caller replaces the
        entity list wholesale, so a diff protocol would need merge logic and
        cross-round index bookkeeping.
      * "you are NOT obliged to agree" -- without it the extractor becomes a
        rubber stamp for the reviewer, and the loop merely relocates the error
        from one model to another instead of correcting it.
    """
    lines: list[str] = ["PRIOR ATTEMPT (yours, on this same passage):"]
    prior = feedback.get("prior") or []
    if prior:
        for i, e in enumerate(prior):
            lines.append(
                f"  [{i}] {e.get('canonical_name', '')!r} -> "
                f"{e.get('class_label') or e.get('class_iri', '')}"
            )
    else:
        lines.append("  (no entities returned)")

    verdicts = [v for v in (feedback.get("verdicts") or [])
                if v.get("verdict") and v.get("verdict") != "correct"]
    if verdicts:
        lines.append("")
        lines.append("REVIEWER FEEDBACK:")
        for v in verdicts:
            idx = v.get("index")
            hint = _VERDICT_HINT.get(str(v.get("verdict")), str(v.get("verdict")).upper())
            line = f"  [{idx}] {hint}"
            better = v.get("better_class_iri")
            if better:
                line += f" -> consider {better}"
            reason = (v.get("reason") or "").strip()
            if reason:
                line += f"  ({reason})"
            lines.append(line)

    missing = feedback.get("missing_entities") or []
    if missing:
        if not verdicts:
            lines.append("")
            lines.append("REVIEWER FEEDBACK:")
        for m in missing:
            line = f"  MISSED: {m.get('canonical_name', '')!r}"
            if m.get("class_iri"):
                line += f" (likely {m['class_iri']})"
            reason = (m.get("reason") or "").strip()
            if reason:
                line += f"  ({reason})"
            lines.append(line)

    note = (feedback.get("note") or "").strip()
    if note:
        lines.append(f"  NOTE: {note}")

    lines.append("")
    lines.append(
        "Redo the extraction for this passage, taking the feedback into "
        "account. You are NOT obliged to agree: keep an assignment the "
        "reviewer questioned if the passage supports it, and do not add a "
        "missed entity that is not actually in the passage. Return the "
        "COMPLETE entity list (not a diff), in the same JSON schema as above."
    )
    return "\n".join(lines)


def concept_extract(
    chunk_text: str,
    candidate_classes: list[dict[str, str]],
) -> tuple[str, str]:
    """Second pass: the CONCEPTS a chunk develops, as opposed to the named
    things it mentions.

    Why a separate call rather than only widening `entity_extract`. Measured
    on a container-shipping news chunk, relaxing the proper-noun rule inside
    the single call moved concept yield from 0 to 1 while the passage
    developed at least five (freight rates, overcapacity, consolidation, the
    boom-bust cycle, the orderbook). One call holding both jobs spends its
    attention on the named entities, which are easier to see and score
    higher-confidence. This pass has one job and a menu narrowed to the
    classes that can actually hold its output.

    Returns the same JSON shape as `entity_extract`, so the caller can run
    both through `_filter_entities` unchanged.
    """
    candidates_block = _render_candidate_block(candidate_classes)

    system = (
        "You identify the CONCEPTS a passage develops -- the ideas, "
        "mechanisms, measures and processes it is ABOUT -- as distinct from "
        "the named people, organizations and places it mentions.\n\n"
        "Someone else has already extracted the proper nouns. Do NOT repeat "
        "that work: no people, no companies, no places, no product names, no "
        "named events. Only concepts.\n\n"
        "WHAT COUNTS AS A CONCEPT HERE:\n"
        "  - A common-noun idea the passage makes a CLAIM about, in any "
        "domain: a quantity (\"related-party revenue\", \"HbA1c\", \"defect "
        "rate\", \"freight rates\"), a condition (\"hypoglycemia\", "
        "\"impairment\", \"overcapacity\"), a process or method "
        "(\"randomization\", \"consolidation\", \"injection molding\"), an "
        "intervention (\"insulin therapy\", \"share buyback\", \"recall\"), "
        "an outcome (\"weight loss\", \"scrap\"), a rule (\"boxed "
        "warning\", \"loan covenant\").\n"
        "  - It must be DEVELOPED, not merely mentioned. The passage says "
        "something about it -- that it rose, collapsed, caused something, is "
        "contested. A word appearing once in a list is not a concept.\n"
        "  - Use the passage's OWN wording, normalised to its most natural "
        "form (prefer the singular unless the plural is how the domain says "
        "it: \"freight rates\", not \"freight rate\").\n"
        "  - Name the KIND, never a reading of it: \"related-party revenue\", "
        "not \"related-party revenue of 35,423\" or \"2025 revenue\". Amounts, "
        "periods and the company it belongs to stay out of the name -- the "
        "graph links those separately.\n"
        "  - Keep the passage's qualifier when it narrows the kind "
        "(\"related-party revenue\", \"overall response rate\").\n\n"
        "WHAT DOES NOT COUNT:\n"
        "  - Empty referring phrases: \"the industry\", \"the report\", "
        "\"the situation\", \"the company\".\n"
        "  - Whole academic fields or topics so broad they describe the "
        "corpus rather than the passage: \"business\", \"economics\", "
        "\"technology\".\n"
        "  - Anything a proper noun names. \"the Panama Canal\" is a place; "
        "\"canal congestion\" is a concept.\n"
        "  - Years, dates, and bare numbers or amounts (\"35,423\", "
        "\"12%\").\n\n"
        "PICKING THE CLASS:\n"
        "  - class_iri MUST come from the CANDIDATE CLASSES list, verbatim, "
        "and MUST be a class denoting an ABSTRACT KIND -- a concept, metric, "
        "measure, process, industry, policy, observation or similar.\n"
        "  - Classes denoting concrete named things (a company kind, a "
        "person kind, a place kind, a product kind) are NOT valid here even "
        "though they appear on the list. If the only fitting class is one of "
        "those, the thing is not a concept -- leave it out.\n"
        "  - If no candidate class denotes an abstract kind, return an EMPTY "
        "list. That is the correct answer, not a failure.\n"
        "  - \"NONE_OF_THESE\" is available when the passage clearly develops "
        "a concept but no abstract class on the menu denotes its kind; put "
        "your own short type name in \"proposed_type\".\n\n"
        "RULES:\n"
        "  - 0 to 5 concepts. Fewer, well-developed concepts beat a long "
        "list. An empty list is a normal answer for a passage that is pure "
        "narrative or pure names.\n"
        "  - canonical_name and short_name are both the concept phrase.\n"
        "  - confidence in [0,1]: how clearly the passage develops it AND how "
        "clearly it instantiates that class.\n"
        "  - Return ONLY JSON, no preamble, no markdown."
    )
    user = (
        "CANDIDATE CLASSES (pick class_iri from this list ONLY, and only "
        "where the class denotes an abstract kind):\n"
        + candidates_block
        + "\n\nTEXT CHUNK:\n```\n"
        + chunk_text
        + "\n```\n\n"
        "Return JSON: {\"entities\": [{\"canonical_name\": ..., "
        "\"short_name\": ..., \"class_iri\": ..., \"confidence\": ...}]}"
    )
    return system, user


def concept_review(
    chunk_text: str,
    candidate_classes: list[dict[str, str]],
    items: list[dict[str, Any]],
) -> tuple[str, str]:
    """`concept_review.py`: check each proposed concept against its passage.

    `items`: [{"id", "name", "class_iri", "class_label"}]. Returns JSON
    {"verdicts": [{"id", "verdict", "better_class_iri", "reason"}]}.
    """
    system = (
        "You review concepts another model extracted from a passage. Each has "
        "an ontology class. Return ONE JSON object and nothing else. For each "
        "concept, work in this order.\n\n"
        "FIRST, class_passes: read \"<concept> is a kind of <class>\" using the "
        "class label and description, and decide whether it is literally true. "
        "Start from what the thing IS: an amount or score you report a number "
        "for, a state, an activity, a technique, a rule, a result, a property "
        "or ability, an occurrence. It only fits a class of the same sort. "
        "\"Bed occupancy rate\" is an amount, not a state; a \"hospital visiting "
        "rule\" is a rule, not a market phenomenon; \"port dredging oversight\" "
        "is an activity, not a kind of Port. Loosely true counts as false.\n\n"
        "THEN the verdict:\n"
        "  keep     -- class_passes is true and the passage says something about it.\n"
        "  move     -- class_passes is false and the sentence is literally true "
        "for another listed class, or class_passes is true and it is also true "
        "for a narrower listed class. Put that class in better_class_iri, copied "
        "verbatim. Test it the same way first: a related topic is not enough.\n"
        "  no_class -- class_passes is false and no listed class passes.\n"
        "  drop     -- too vague to mean anything alone (\"importance\", "
        "\"progress\"), or only mentioned with nothing said about it. Never drop "
        "because the class is wrong.\n\n"
        "RULES:\n"
        "  - A specific named thing (a product, a trial, a law, a facility) may "
        "appear here. Another step handles names. Do not drop it for being "
        "named; only check its class.\n"
        "  - Give a reason of at most 12 words for anything but keep.\n"
        "  - Answer every id."
    )
    lines = "\n".join(
        f'{i["id"]}. {i["name"]} -- class: {i["class_iri"]} ({i["class_label"]})'
        for i in items
    )
    user = (
        "CLASSES:\n" + _render_candidate_block(candidate_classes)
        + "\n\nPASSAGE:\n```\n" + chunk_text + "\n```\n\n"
        + "CONCEPTS TO REVIEW:\n" + lines + "\n\n"
        + 'Return JSON: {"verdicts": [{"id": ..., "class_passes": true|false, "verdict": '
        + '"keep"|"move"|"drop"|"no_class", "better_class_iri": ..., "reason": ...}]}'
    )
    return system, user


def entity_validate(
    chunk_text: str,
    candidate_classes: list[dict[str, str]],
    entities: list[dict[str, Any]],
) -> tuple[str, str]:
    """Review a pass of `entity_extract` output: is each entity real, and is
    its class the right KIND of thing?

    Deliberately run on a DIFFERENT, stronger model than the extractor -- a
    model reviewing its own output rubber-stamps it, and the errors being
    hunted here (an individual minted as a class, a same-topic sibling
    substituted for the real type) are exactly the ones the extractor
    produced in the first place.

    `entities` carry {index, canonical_name, short_name, class_iri,
    class_label, class_description}. Rendering the label AND description is
    load-bearing: shown only `.../merged#ChollaUnit4` a reviewer cannot see
    the problem, but shown `ChollaUnit4 - "a specific power plant unit
    referenced in Arizona SIP"` the individual-shaped description is
    self-evidently disqualifying.

    Returns JSON: {verdicts: [...], missing_entities: [...], note: str}
    """
    candidates_block = _render_candidate_block(candidate_classes)

    entity_lines: list[str] = []
    for e in entities:
        label = (e.get("class_label") or "").strip()
        descr = (e.get("class_description") or "").strip()
        descr_short = descr[:120] + ("..." if len(descr) > 120 else "")
        entity_lines.append(
            f"  [{e.get('index')}] {e.get('canonical_name', '')!r}"
            f" (as written: {e.get('short_name') or e.get('canonical_name', '')!r})"
            f"\n        assigned class: {e.get('class_iri', '')}"
            f"\n        class label:    {label or '(unlabelled)'}"
            + (f"\n        class descr:    {descr_short}" if descr_short else "")
        )
    entities_block = "\n".join(entity_lines)

    system = (
        "You audit entity extraction. Another model read a passage, pulled "
        "out named entities, and assigned each one an ontology class from a "
        "fixed menu. Your job is to check that work. Return ONE JSON object "
        "and nothing else.\n\n"
        "WHAT MAKES A CLASS ASSIGNMENT WRONG -- the failure that matters most:\n"
        "  - The assigned \"class\" is not a KIND of thing, it is ONE SPECIFIC "
        "THING. \"ChollaUnit4\", \"ASU2019-01\", \"Boeing 737 MAX\" are "
        "individuals; a real class answers \"what kind of thing is it?\" "
        "(\"PowerPlantUnit\", \"AccountingStandardUpdate\", \"AircraftModel\"). "
        "If the assigned class is itself a proper noun, a serial or document "
        "code, or one named facility, the verdict is \"wrong_class\" -- point "
        "at the nearest genuine KIND in the menu, or \"no_class_fits\" if the "
        "menu has none.\n"
        "  - The assigned class is a DISJUNCTION (\"X or Y\"). That is not a "
        "class.\n"
        "  - The assigned class merely shares a TOPIC with the entity. Being "
        "about the same subject is not being an instance of it: a furniture "
        "retailer named as a shipping CUSTOMER is not a shipping carrier; a "
        "city in a utility filing is not a utility; a canal is not a region.\n"
        "  - A named PERSON is typed as an organization, or vice versa.\n\n"
        "VERDICTS (exactly one per entity):\n"
        "  correct        -- real entity, and the class is a reasonable KIND for it\n"
        "  wrong_class    -- real entity, but a better class exists IN THE MENU\n"
        "  not_an_entity  -- neither a named entity nor a concept the passage "
        "develops (an empty referring phrase like \"the report\", a bare "
        "year, a section heading). A common-noun CONCEPT assigned to a class "
        "denoting an abstract kind is a legitimate entity here -- judge it on "
        "whether the passage develops it, not on whether it is capitalised.\n"
        "  no_class_fits  -- real entity, but NOTHING in the menu denotes its kind\n"
        "  not_in_text    -- this entity does not appear in the passage at all\n\n"
        "RULES:\n"
        "  - \"better_class_iri\" MUST be copied verbatim from the CANDIDATE "
        "CLASSES menu. An IRI that is not on the menu is discarded and your "
        "verdict is ignored.\n"
        "  - Judge against the PASSAGE. Do not use world knowledge to justify "
        "an assignment the passage does not support.\n"
        "  - \"no_class_fits\" is a NORMAL answer. A menu that lacks the right "
        "class is a fact about the ontology, not a reason to accept a wrong "
        "assignment.\n"
        "  - Do NOT re-verdict an entity as wrong just to look useful. If the "
        "class is a reasonable KIND for the entity, answer \"correct\" -- a "
        "near-tie between two sensible classes is \"correct\", not "
        "\"wrong_class\".\n"
        "  - missing_entities is NOT optional housekeeping -- it is half the "
        "job, and in practice the half that gets skipped. Before you answer, "
        "RE-READ the passage looking specifically for:\n"
        "      * every named PERSON, especially anyone quoted (\"X said\", "
        "\"X told reporters\") or given a title (\"Chief Financial Officer "
        "Ramon Fernandez\"). A person who speaks the passage's central claim "
        "being absent from the extraction is a serious miss, not a minor "
        "one;\n"
        "      * named ORGANIZATIONS and PLACES the extraction passed over;\n"
        "      * where a candidate class denotes an ABSTRACT KIND (concept, "
        "metric, process, industry, policy), the significant CONCEPTS the "
        "passage develops.\n"
        "    List each as a missing entity, in the passage's own wording -- "
        "do not invent. Years and dates are handled by a separate pass, so "
        "never list them.\n"
        "    canonical_name is the entity's OWN name and nothing else. Strip "
        "any title or affiliation the passage attaches to it: from \"CMA CGM "
        "Chief Financial Officer Ramon Fernandez\" the entity is \"Ramon "
        "Fernandez\", and CMA CGM is a SEPARATE entity. Put the role in "
        "`reason`, not in the name.\n"
        "    An extraction with no wrong classes can still be INCOMPLETE. "
        "Reporting nothing missing is a claim that every named person, "
        "organization and place in the passage was already captured -- only "
        "make it after you have checked.\n"
        "  - Return a verdict for EVERY index, exactly once.\n"
        "  - Return ONLY JSON, no preamble, no markdown."
    )
    user = (
        "CANDIDATE CLASSES (the same menu the extractor saw):\n"
        + candidates_block
        + "\n\nPASSAGE:\n```\n"
        + chunk_text
        + "\n```\n\nEXTRACTED ENTITIES TO REVIEW:\n"
        + (entities_block or "  (none)")
        + "\n\nReturn JSON: {\"verdicts\": [{\"index\": 0, \"verdict\": "
        "\"correct|wrong_class|not_an_entity|no_class_fits|not_in_text\", "
        "\"better_class_iri\": null, \"reason\": \"...\"}], "
        "\"missing_entities\": [{\"canonical_name\": ..., \"short_name\": ..., "
        "\"class_iri\": ..., \"reason\": ...}], "
        "\"note\": \"one or two sentences about this passage as a whole\"}"
    )
    return system, user


def artifact_chunk_extract_with_entities(
    chunk_text: str,
    entities: list[dict[str, str]],
) -> tuple[str, str]:
    """Phase 2 Milestone E (revised): entity-grounded Claim/Finding/
    Observation extraction.

    `entities` is the list of entities present in this chunk (from
    extract-entities). Each item: {canonical_name, short_name,
    class_label}.

    Adds an ENTITY NAMING REQUIREMENT to the base prompt: forces the
    LLM to use canonical entity names instead of generic terms.
    If `entities` is empty, falls back to the original generic prompt.
    """
    if not entities:
        return artifact_chunk_extract(chunk_text)

    entity_lines = []
    for e in entities:
        name = e.get("canonical_name") or e.get("short_name") or ""
        cls = e.get("class_label") or ""
        if name:
            entity_lines.append(f"  - {name} ({cls})" if cls else f"  - {name}")
    entities_block = "\n".join(entity_lines)

    system = (
        "You extract structured intelligence artifacts from text chunks.\n\n"
        "Return ONE JSON object with FOUR keys: `claims`, `findings`, "
        "`observations`, `events`.\n\n"
        "claims / findings / observations have THIS shape:\n"
        "  {\n"
        "    \"text\": \"<the claim/finding/observation as a standalone sentence>\",\n"
        "    \"confidence\": <float 0-1>,\n"
        "    \"evidence_status\": \"backed\" | \"partial\" | \"unbacked\",\n"
        "    \"claim_source\": \"<who made the claim>\" | null,\n"
        "    \"time_scope\": \"<time period the claim applies to>\" | null\n"
        "  }\n\n"
        "events have THIS DIFFERENT shape:\n"
        "  {\n"
        "    \"text\": \"<a standalone sentence describing the event>\",\n"
        "    \"confidence\": <float 0-1>,\n"
        "    \"event_date\": \"<YYYY-MM-DD>\" | null,\n"
        "    \"event_start_date\": \"<YYYY-MM-DD>\" | null,\n"
        "    \"event_end_date\": \"<YYYY-MM-DD>\" | null,\n"
        "    \"event_category\": \"<short label>\" | null\n"
        "  }\n\n"
        "DEFINITIONS:\n"
        "  - Claim: a factual assertion the text MAKES (e.g. \"X owns "
        "30% of Y\"). Specific and verifiable.\n"
        "  - Finding: an analytical conclusion or insight (e.g. \"the "
        "trend suggests Z is accelerating\"). Goes beyond raw facts.\n"
        "  - Observation: a raw factual statement directly visible in "
        "the text (e.g. \"price rose 5% in March\").\n"
        "  - Event: a happening anchored to a date or date range. "
        "Examples: study publication, market-research release, "
        "product launch, election, company founding, regulation "
        "effective date, crisis incident, war start/end. Use "
        "event_date for a single-day event; use event_start_date + "
        "event_end_date for a ranged event. event_category is an "
        "optional short label like \"study\", \"publication\", "
        "\"release\", \"election\", \"founding\", \"campaign\", "
        "\"regulation\", \"incident\".\n\n"
        "EVIDENCE STATUS (READ CAREFULLY):\n"
        "  - \"backed\"   = the chunk supplies the reasoning, source, "
        "or data that supports this claim (e.g. a study cited, a "
        "number with calculation, an authority quoted).\n"
        "  - \"partial\"  = some support is given but it's incomplete "
        "(an assertion with a vague reference or partial figures).\n"
        "  - \"unbacked\" = the chunk asserts the claim WITHOUT any "
        "reasoning or supporting data (e.g. \"X is significant\" with "
        "no explanation of why, or \"experts say\" with no expert named).\n"
        "  Note: this is about whether the SOURCE TEXT supports the "
        "claim, not whether the claim happens to be true.\n\n"
        "CLAIM SOURCE (who made the claim, if identifiable):\n"
        "  - e.g. \"the report itself\", \"BYD's CEO\", \"a 2024 Reuters "
        "article\", \"the World Bank\", \"the document author\".\n"
        "  - If the source is just \"the document\" (no named author), "
        "use \"the document itself\".\n"
        "  - If you cannot identify who made the claim, set to null.\n\n"
        "TIME SCOPE (what time period the claim applies to):\n"
        "  - e.g. \"2024\", \"first half of 2022\", \"Q1 2024\", "
        "\"2022-2024\", \"since 2020\", \"as of January 2026\".\n"
        "  - If the claim is time-agnostic (a definition, a structural "
        "statement), set to null.\n\n"
        "ENTITY NAMING REQUIREMENT:\n"
        "  - You will be given a list of canonical ENTITIES present in this "
        "chunk. Whenever your Claim / Finding / Observation refers to one of "
        "these entities, you MUST use its EXACT canonical name as listed.\n"
        "  - NEVER substitute generic terms when the chunk's subject is in "
        "the entity list. Replace \"the company\" with the company's name, "
        "\"the country\" with the country's name, \"the report\" with the "
        "report's title, etc.\n"
        "  - If multiple entities are involved in one assertion, name all of them.\n"
        "  - If an assertion is about something NOT in the entity list "
        "(an abstract concept, a generic group), generic phrasing is fine.\n\n"
        "GUIDELINES:\n"
        "  - 0 to 8 of each type per chunk; only include items the "
        "text actually supports.\n"
        "  - `text` should be the artifact as a standalone sentence "
        "with specific names, numbers, and dates verbatim from the chunk.\n"
        "  - `confidence` is a float in [0,1] reflecting how directly "
        "the chunk supports the artifact.\n"
        "  - Skip items that are too vague to be useful.\n"
        "  - Return ONLY the JSON object -- no preamble, no markdown."
    )
    user = (
        "ENTITIES IN THIS CHUNK (use the canonical names below in your output):\n"
        + entities_block
        + "\n\nTEXT CHUNK:\n```\n"
        + chunk_text
        + "\n```\n\n"
        "Return the JSON now. Each claim/finding/observation item must "
        "include text, confidence, evidence_status, claim_source, and "
        "time_scope. Each event item must include text, confidence, "
        "event_date, event_start_date, event_end_date, and event_category "
        "(use null for unknown date fields)."
    )
    return system, user


def embed_digest(text: str, target_tokens: int = 6000) -> tuple[str, str]:
    """Last-resort compression tier for an oversize document summary,
    used ONLY to compute `documents.embedding`.

    Distinct from `document_summarize`, which writes readable prose and
    therefore sometimes fails to shrink at all (its output is then longer
    than its input and the embedder hard-truncates, silently dropping the
    tail of the document from its vector). This prompt asks for a dense
    retrieval index instead of prose: no sentences, no transitions, just
    the terms a searcher would use.

    Keeping BOTH the brand and generic name of every product is called
    out explicitly. A document vector that carries only "MOUNJARO" cannot
    be found by a query saying "tirzepatide", which is the document-level
    form of the exact bug that motivated corpus-mined aliases.

    Dispatched through the existing `document_summarize` task name, so no
    models.yaml preset needs a new entry.
    """
    system = (
        "You compress a document into a DENSE RETRIEVAL DIGEST -- the text "
        "that will be embedded so this document can be found by search. It "
        "is never shown to a reader, so write no prose.\n\n"
        "INCLUDE, densely and without connectives:\n"
        "  - Every proper noun: products, organizations, people, places.\n"
        "  - EVERY name a thing goes by. If the document gives both a "
        "brand and a generic name, a ticker and a company name, or an "
        "acronym and its expansion, keep BOTH -- a searcher may use "
        "either one.\n"
        "  - Key figures with their units, dates and periods, and the "
        "topics/sections the document covers.\n\n"
        "OMIT: narrative, transitions, hedging, boilerplate, legal "
        "disclaimers, repeated headers.\n\n"
        f"HARD LIMIT: stay under {target_tokens} tokens (~{target_tokens * 3} "
        "characters). Being well under is fine. Return ONLY the digest."
    )
    user = f"DOCUMENT:\n{text}\n\nWrite the retrieval digest now."
    return system, user


def document_type_label(text: str) -> tuple[str, str]:
    """Corpus selection: name the KIND of document this is, so subset
    selection can guarantee at least one document per type.

    The label is a coverage key, not a description -- two 10-K filings from
    different US issuers must produce the SAME string, while a US 10-K and an
    EU annual report must produce DIFFERENT ones. Jurisdiction and subject
    area are part of the type precisely because they change the vocabulary an
    ontology has to cover: US and EU financial disclosure use different
    regulatory terms, and an oncology paper and a materials-science paper
    share almost no domain classes.

    Returns bare JSON:
      {"doc_type": "financial report", "region": "US",
       "subject": "", "confidence": 0.9}

    `region` and `subject` are optional refinements the caller folds into the
    final label (-> "financial report (US)"). Both empty is normal for a
    genre with no meaningful split, e.g. a generic whitepaper.

    Dispatched through the existing `document_summarize` task name -- PROMPTS
    keys and router task names are independent lookups -- so no models.yaml
    preset needs a new entry on a live deployment.
    """
    system = (
        "You classify a document by its KIND, for corpus coverage sampling. "
        "Return ONE JSON object and nothing else -- no prose, no markdown "
        "fences.\n\n"
        "Keys:\n"
        '  - "doc_type": the genre, lowercase, 1-4 words. Examples: '
        '"financial report", "drug label", "research paper", "whitepaper", '
        '"news article", "regulatory filing", "clinical trial protocol", '
        '"press release", "patent", "technical specification".\n'
        '  - "region": the jurisdiction or country the document belongs to, '
        'as a short code or name ("US", "EU", "China", "Japan"). Use "" if '
        "the document is not jurisdiction-specific.\n"
        '  - "subject": the research area, 1-3 words. Use this ONLY for '
        "academic or scientific papers, where the field genuinely changes the "
        'vocabulary ("oncology", "battery chemistry"). For EVERY other genre '
        'use "" -- a news article about fertilizer is still just a news '
        "article.\n"
        '  - "confidence": 0.0-1.0.\n\n'
        "RULES THAT MATTER:\n"
        "  - Be CONSISTENT, and prefer the BLUNTEST label that fits. Two "
        "documents of the same kind must get the identical doc_type string. "
        "This is a bucketing task, not a description task: a label only you "
        "would produce is a wrong label.\n"
        "  - Describe what the document IS, never what it is about. A news "
        'article about a merger is "news article", not "merger analysis". An '
        'article forecasting an industry is "news article", not "industry '
        'outlook report" or "trend report".\n'
        "  - Prefer a label from this list whenever one fits; only invent one "
        "if nothing here is close:\n"
        '      news article, research paper, whitepaper, financial report, '
        "regulatory filing, drug label, clinical trial protocol, press "
        "release, patent, technical specification, marketing material, "
        "legal contract, government report, book or manual\n"
        '  - Set "region" ONLY when doc_type is one of exactly these:\n'
        "      financial report, regulatory filing, drug label, clinical "
        "trial protocol, government report, patent, legal contract\n"
        "    Those are jurisdiction-bound: the rules differ by country, so "
        "the vocabulary does. For EVERY other genre leave it \"\" -- a "
        "whitepaper written in Taiwan is just a whitepaper.\n"
        "  - An annual report, a 10-K, a 20-F and an audited financial "
        'statement are ALL "financial report". Do not label some of them '
        '"regulatory filing" -- reserve that for non-financial regulatory '
        "submissions.\n"
        "  - Do not invent a type to be distinctive. Reuse the ordinary name."
    )
    user = f"DOCUMENT:\n{text}\n\nReturn the JSON classification now."
    return system, user


def document_type_consolidate(labels: list[str]) -> tuple[str, str]:
    """Corpus selection: merge near-duplicate document-type labels into a
    canonical set, in ONE call over the distinct labels only.

    Per-document labeling drifts even at temperature 0 -- "U.S. financial
    report", "financial report (US)" and "annual financial report (US)" are
    one type described three ways. Left alone, each spurious variant claims
    its own guaranteed slot in the subset and quietly inflates the sample.
    This runs once per corpus over the distinct strings, so it costs one call
    regardless of corpus size.

    Returns bare JSON mapping EVERY input label to its canonical form:
      {"U.S. financial report": "financial report (US)", ...}
    """
    listing = "\n".join(f"  - {label}" for label in labels)
    system = (
        "You canonicalize a list of document-type labels produced "
        "independently for different documents. The same kind of document "
        "has often been described several ways; your job is to collapse "
        "those variants onto one spelling.\n\n"
        "Return ONE JSON object and nothing else -- no prose, no markdown "
        "fences. Map EVERY input label to its canonical form. A label that "
        "needs no change maps to itself. Never drop a label.\n\n"
        "MERGE these:\n"
        "  - Spelling, punctuation, word order, abbreviation "
        '("U.S." = "US"), and redundant qualifiers.\n'
        "  - Near-synonym genre names for the same kind of document: "
        '"industry outlook report", "trend report" and "market analysis" are '
        'all "news article" if that is what they are. Collapse an invented, '
        "over-specific genre onto the ordinary one already in the list.\n"
        "  - Same genre differing ONLY by a topic/industry qualifier: "
        '"news article (fertilizer industry)" merges into "news article". '
        "The topic is what the document is ABOUT, not what it IS.\n"
        "  - Same genre where one has a region and another has none: "
        '"drug label" and "drug label (US)" are one type. Merge onto '
        "whichever form appears more often in the list.\n"
        "  - A region qualifier on a genre that is NOT jurisdiction-bound: "
        '"whitepaper (Taiwan)" and "whitepaper (US)" both merge into '
        '"whitepaper". Only these genres may keep a region: financial '
        "report, regulatory filing, drug label, clinical trial protocol, "
        "government report, patent, legal contract.\n\n"
        "NEVER merge these:\n"
        "  - Labels differing by jurisdiction or region. "
        '"drug label (US)" and "drug label (EU)" are DIFFERENT types and must '
        "both survive -- merging them erases a distinct regulatory vocabulary "
        "from the sample.\n"
        "  - Research/scientific papers differing by field: "
        '"research paper (oncology)" != "research paper (battery chemistry)".\n'
        "  - Genuinely different genres "
        '("research paper" != "whitepaper", "drug label" != "clinical trial '
        'protocol").\n\n'
        "Prefer the shortest clear form as canonical, keeping any region (or "
        'a research field) in parentheses: "financial report (US)".'
    )
    user = (
        f"LABELS:\n{listing}\n\n"
        "Return the JSON mapping from each label to its canonical form now."
    )
    return system, user


# Catch-all predicates from the upstream vocabularies. These are TRUE of
# almost any two co-mentioned entities, which is exactly why a model reaches
# for them when nothing specific fits -- they are demoted in the prompt rather
# than removed, because occasionally they are the honest answer.
GENERIC_PREDICATE_IRIS: frozenset[str] = frozenset({
    # The reserved fallback (predicates.GRAPHRAG_RELATED_TO), listed last-resort
    # like every other catch-all. Spelled out rather than imported so this
    # module stays import-free.
    "https://veerla-ramrao.ai/ontology/graphrag#relatedTo",
    "http://xmlns.com/foaf/0.1/topic",
    "http://xmlns.com/foaf/0.1/knows",
    "http://xmlns.com/foaf/0.1/interest",
    "http://xmlns.com/foaf/0.1/made",
    "http://xmlns.com/foaf/0.1/page",
    "http://www.w3.org/ns/org#linkedTo",
    "http://www.w3.org/2004/02/skos/core#related",
    "http://www.w3.org/2004/02/skos/core#relatedMatch",
    # The PARENT property of the two above, and the one actually reached for:
    # `related` and `relatedMatch` were listed while `semanticRelation` was
    # not, so the catch-all with the broadest domain stayed promoted. On the
    # financial corpus it took 6 of 21 edges (29%) -- all of them related-party
    # disclosures for which `hasSignificantInfluenceOver`, the precise IFRS
    # concept, existed in the same ontology and was used correctly once.
    "http://www.w3.org/2004/02/skos/core#semanticRelation",
    "http://www.w3.org/2004/02/skos/core#broader",
    "http://www.w3.org/2004/02/skos/core#narrower",
    "http://purl.org/dc/terms/relation",
})


def relationship_repair(
    chunk_text: str,
    rejects: list[dict[str, str]],
    candidate_predicates: list[dict[str, str]],
) -> tuple[str, str]:
    """Rescue pass: re-home claims the strict type check rejected.

    These claims are NOT hallucinations. Each already cleared "the quote occurs
    in this chunk" and "the quote names both entities"; what failed is that the
    strict menu -- predicates whose declared domain AND range both match the
    entities' classes -- offered a median of 8 options out of 620 on the news
    corpus, so a real relationship got forced onto the nearest wrong predicate.

    Here the model sees a WIDER menu (either end matching) and the rejected
    claim, and is asked to name the relationship properly or drop it. The
    canonical case: `Google --hasSubOrganization--> DeepMind` quoting "Google
    acquired DeepMind for $650 million" should become `acquires`, a predicate
    that was in the ontology the whole time.
    """
    reject_lines = "\n".join(
        f'  [{i}] {r["subject"]} --{r["predicate_label"]}--> {r["object"]}\n'
        f'      quote: "{r["evidence"]}"'
        for i, r in enumerate(rejects)
    )
    pred_lines = "\n".join(
        f"  - {p['iri']} ─ {p.get('label') or '?'}"
        f"  [{p.get('domain_label') or '?'} -> {p.get('range_label') or '?'}]"
        for p in candidate_predicates
    )
    system = (
        "Each claim below was extracted from the passage with a quote that "
        "really occurs in it and really names both entities -- but the "
        "predicate chosen was a poor fit, because the model that produced it "
        "had only a handful of predicates to choose from. You are given a "
        "WIDER list. Re-express each claim with the predicate that actually "
        "fits, or drop it.\n\n"
        "Return ONE JSON object and nothing else -- no prose, no fences.\n\n"
        "RULES THAT MATTER:\n"
        "  - subject / object: copy VERBATIM from the claim. You may SWAP them "
        "if the quote states the relationship the other way round; do not "
        "rename them.\n"
        "  - predicate_iri: copy ONE IRI VERBATIM from the PREDICATES list.\n"
        "  - evidence: keep the SAME quote. Do not substitute another.\n"
        "  - Choose the predicate the QUOTE supports, reading it literally. "
        "'X acquired Y' is an acquisition, not a sub-organization. 'Y received "
        "funding from X' means Y is funded by X.\n"
        "  - DROPPING IS CORRECT when no predicate in the list expresses what "
        "the quote says. Emit fewer relationships than you were given rather "
        "than forcing a fit -- a wrong edge is worse than a missing one.\n"
        "  - Do not invent claims. Every output must correspond to an input "
        "claim, with at most its predicate changed and its ends swapped."
    )
    user = (
        "PREDICATES (predicate_iri must come from here):\n" + pred_lines
        + "\n\nPASSAGE:\n```\n" + chunk_text + "\n```\n\n"
        + "CLAIMS TO RE-EXPRESS OR DROP:\n" + reject_lines
        + '\n\nReturn JSON: {"relationships": [{"subject": ..., '
          '"predicate_iri": ..., "object": ..., "evidence": ...}]}'
    )
    return system, user


def relationship_verify(
    chunk_text: str,
    claims: list[dict[str, str]],
) -> tuple[str, str]:
    """Third pass: does each quoted span ACTUALLY support its claim?

    The evidence check in the write path verifies a quote OCCURS in the chunk.
    It cannot verify the quote SAYS the thing -- and on the news corpus that
    gap produced edges whose own evidence contradicted them, most starkly
    `OpenAI --filesLawsuitAgainst--> Sara Silverman` quoting "Copyright
    lawsuits filed against OpenAI BY Sara Silverman", plus
    `OpenAI --hasMember--> Bill Gates` quoting a sentence about demonstrating
    GPT-4 to him.

    One batched call per chunk judges every surviving claim at once, so the
    cost is one cheap call rather than one per edge. The model returns a
    verdict per claim by INDEX, and anything it does not affirm is dropped.

    Returns JSON: {verdicts: [{index, verdict, reason}]} where verdict is
      "supported"  -- the quote states this claim in this direction
      "reversed"   -- the quote states it with subject and object swapped
      "unsupported"-- the quote does not state this claim at all
    """
    def _claim_line(i: int, c: dict[str, Any]) -> str:
        # The declared domain/range are rendered when the caller supplies them.
        # Without it the auditor sees only a camelCase label and has to guess
        # the predicate's semantics -- which is how "Northern Powergrid
        # --monitors--> Gas and Electricity Markets Authority" was affirmed
        # against a quote reading "enforced BY the Authority".
        shape = ""
        if c.get("domain_label") and c.get("range_label"):
            shape = (f'\n      means: <{c["domain_label"]}> '
                     f'{c["predicate_label"]} <{c["range_label"]}>')
        return (f'  [{i}] {c["subject"]} --{c["predicate_label"]}--> '
                f'{c["object"]}{shape}\n      quote: "{c["evidence"]}"')

    claim_lines = "\n".join(_claim_line(i, c) for i, c in enumerate(claims))
    system = (
        "You audit extracted relationship claims against the quote offered as "
        "proof. Return ONE JSON object and nothing else -- no prose, no "
        "markdown fences.\n\n"
        "For each numbered claim, decide what the QUOTE states:\n"
        '  - "supported"   : the quote asserts this exact claim, subject and '
        "object in this direction.\n"
        '  - "reversed"    : the quote asserts the relationship the other way '
        "round (subject and object swapped).\n"
        '  - "unsupported" : the quote does not assert this relationship -- it '
        "is about something else, names only one of the two, or merely "
        "mentions them together.\n\n"
        "RULES THAT MATTER:\n"
        "  - Judge ONLY the quote. Do NOT use world knowledge, and do not use "
        "the rest of the passage to rescue a quote that does not say it.\n"
        "  - A quote may be several sentences so that it contains a name and a "
        "later pronoun or role phrase for it (\"Bankman-Fried ... the exchange "
        "he founded\"). Resolve such a reference ONLY to a name that appears "
        "EARLIER IN THE SAME QUOTE, and only when it unambiguously points to "
        "it. Then judge the sentence that makes the claim. A quote whose "
        "sentences merely sit next to each other -- one names A, another names "
        "B, and no sentence states how A and B relate -- is \"unsupported\".\n"
        "  - Co-occurrence is NOT a relationship. 'A demonstrated X to B' does "
        "not make B a member of A. 'A and B were both listed' does not make "
        "them related.\n"
        '  - Direction is the point. "lawsuits filed against A by B" means B '
        "sued A.\n"
        "  - PASSIVE VOICE INVERTS THE DIRECTION, and it is the single most "
        "common way these claims go wrong. \"A's licenses are enforced by B\" "
        "means B enforces A. \"A is regulated by B\", \"A is owned by B\", "
        "\"A is a subsidiary of B\", \"A was acquired by B\" all put B in the "
        "SUBJECT position. Before answering \"supported\", find the actor in "
        "the quote and check it is on the left of the arrow.\n"
        "  - A claim whose predicate is a plain phrase (\"was born in\") is "
        "judged the same way: supported only if the quote states THAT "
        "relation between them, in that direction.\n"
        "  - A LIST IS NOT AN ASSERTION. A quote that just enumerates names -- "
        "separated by commas, semicolons or parentheses, as in \"B Transmission "
        "(B Canada/AltaLink); B Renewables; HomeServices\" -- states that these "
        "things exist, not how they relate. Answer \"unsupported\".\n"
        "  - Check the claim against the \"means:\" line when one is given. If "
        "the subject is not the kind of thing the predicate takes on the left, "
        "the claim is at best reversed, and more likely unsupported: a "
        "REGULATOR is not a MEMBER of the company it regulates.\n"
        "  - Be strict. When in doubt, answer \"unsupported\" -- a dropped "
        "true edge costs far less than a confident false one.\n"
        "  - Return a verdict for EVERY index, exactly once."
    )
    user = (
        "PASSAGE (for context only -- judge the quote):\n```\n"
        + chunk_text + "\n```\n\nCLAIMS:\n" + claim_lines
        + '\n\nReturn JSON: {"verdicts": [{"index": 0, "verdict": '
          '"supported"|"reversed"|"unsupported", "reason": "..."}]}'
    )
    return system, user


def relationship_extract(
    chunk_text: str,
    entities: list[dict[str, str]],
    candidate_predicates: list[dict[str, str]],
    *,
    max_relationships: int = 10,
    already_found: list[str] | None = None,
) -> tuple[str, str]:
    """Phase 2 Milestone C, second pass: relationships between entities ALREADY
    extracted from this chunk.

    Why a second call rather than one combined request: the predicate menu can
    only be narrowed to the entities' ACTUAL classes once those entities exist.
    In the combined version predicates were derived from the chunk's top-50
    candidate CLASSES, so the model was shown a median of 12 predicates while
    holding 4-5 entities, most of which no offered predicate fitted -- measured
    669 of 1,140 proposals rejected on domain/range alone.

    `entities` are {canonical_name, class_label} for this chunk only.
    `candidate_predicates` are {iri, label, domain_label, range_label} whose
    domain AND range both match classes those entities actually have.

    Returns JSON:
      {relationships: [{subject, predicate_iri, object, evidence, confidence}]}

    `evidence` is a VERBATIM span from the chunk. The caller checks it really
    occurs in the text and drops the relationship otherwise -- narrowing the
    menu weakens the type check (offer and check now share a basis), so this
    replaces the protection that removes.
    """
    ent_lines = "\n".join(
        f"  - {e['canonical_name']}  [{e.get('class_label') or '?'}]"
        for e in entities
    )

    def _fmt(p: dict[str, str]) -> str:
        return (f"  - {p['iri']} \u2500 {p.get('label') or '?'}"
                f"  [{p.get('domain_label') or '?'} -> "
                f"{p.get('range_label') or '?'}]")

    # Split the menu. Catch-all predicates fit almost any pair of entities, so
    # offered flat they crowd out the specific ones: measured on the news
    # corpus, org:hasMember + org:linkedTo + foaf:topic took 37 of 65 edges
    # (57%) while every corpus-specific predicate the ontology minted for that
    # run -- competesWith, filesLawsuitAgainst, integrates, backs -- shared 12.
    # Listing them separately, under a rule that they are a fallback, makes the
    # model rule out a precise predicate before reaching for a vague one.
    specific = [p for p in candidate_predicates
                if p["iri"] not in GENERIC_PREDICATE_IRIS]
    generic = [p for p in candidate_predicates
               if p["iri"] in GENERIC_PREDICATE_IRIS]
    pred_lines = "\n".join(_fmt(p) for p in specific) or "  (none)"
    if generic:
        pred_lines += ("\n\nLAST-RESORT PREDICATES (vague -- use ONLY if no "
                       "predicate above fits):\n"
                       + "\n".join(_fmt(p) for p in generic))
    # already_found: the SECOND pass. The first pass's accepted relationships
    # are shown and only the ones it missed are asked for -- a single pass
    # finds a different ~70% of a chunk's relationships on each run.
    _gap = (
        "A FIRST PASS has already extracted the relationships listed under "
        "ALREADY FOUND. Your job now is to find what it MISSED: relationships "
        "the passage states that are NOT already listed (the same pair with "
        "subject and object swapped counts as listed). Return ONLY new "
        "relationships -- an empty list is the correct answer when nothing was "
        "missed. Every rule below still applies.\n\n"
    ) if already_found is not None else ""
    system = (
        _gap +
        "You identify RELATIONSHIPS that a passage explicitly asserts between "
        "entities that have ALREADY been extracted from it. Return ONE JSON "
        "object and nothing else -- no prose, no markdown fences.\n\n"
        "For each relationship:\n"
        "  - subject / object: copy a canonical_name VERBATIM from the ENTITIES "
        "list. Never introduce a name that is not on that list.\n"
        "  - predicate_iri: copy ONE IRI VERBATIM from the PREDICATES list. Do "
        "not invent, abbreviate or reformat it.\n"
        "  - evidence: the VERBATIM sentence or clause from the passage that "
        "states this relationship. It must appear in the passage character for "
        "character. Do not paraphrase. It MUST NAME BOTH the subject and the "
        "object -- a sentence mentioning only one of them does not state a "
        "relationship between them.\n"
        "  - WHEN THE STATING SENTENCE USES A PRONOUN OR ROLE for one of them "
        "(\"he\", \"the company\", \"her father\", \"the Gangs of New York "
        "director\"), extend the quote BACKWARDS to begin at the words that "
        "NAME that entity, and copy everything in between unchanged. Example: "
        "for \"Alameda Research is a hedge fund. Bankman-Fried founded it in "
        "2017.\" quote exactly that, not just \"Bankman-Fried founded it in "
        "2017.\" The quote must stay ONE continuous span of at most 3 "
        "sentences -- never skip text, never join separate passages. If the "
        "name is further back than that, do not emit the relationship.\n"
        "  - relation: ONLY when predicate_iri is "
        "https://veerla-ramrao.ai/ontology/graphrag#relatedTo -- a short verb "
        "phrase (2-6 words) taken from the quote, read subject -> object, "
        "saying HOW they relate: \"was born in\", \"alleges fraud "
        "against\", \"signed for\". Omit it for every other predicate.\n"
        "  - confidence: float in [0,1].\n\n"
        "RULES THAT MATTER:\n"
        "  - graphrag#relatedTo is the LAST resort. Use it ONLY when the "
        "passage explicitly states a relationship between the two AND no "
        "other listed predicate expresses it. It is never for two entities "
        "that merely appear together, sit in the same list, or share a "
        "topic -- the quote must still state how they relate.\n"
        "  - Assert ONLY what the passage states. Do NOT use world knowledge. "
        "Two entities appearing near each other is NOT a relationship.\n"
        "  - If you cannot quote a span that states it, do not emit it.\n"
        "  - READ YOUR OWN QUOTE BEFORE EMITTING. It must assert THIS claim in "
        "THIS direction. 'Lawsuits filed against A by B' means B sued A, NOT "
        "that A sued B. If the quote states the reverse, swap subject and "
        "object or drop the relationship.\n"
        "  - Prefer the MOST SPECIFIC predicate that fits. Reach for a "
        "last-resort predicate only when no specific one applies.\n"
        "  - Each predicate shows [Domain -> Range]: the subject must be of the "
        "domain type and the object of the range type. Respect direction -- "
        "'A causes B' and 'B causes A' are different claims.\n"
        "  - RETURNING AN EMPTY LIST IS THE CORRECT ANSWER when the passage "
        "asserts none of these relationships. Do not force a match merely "
        "because a predicate is offered.\n"
        f"  - At most {max_relationships} relationships.\n\n"
        "BEFORE YOU FINISH -- completeness check:\n"
        "  Every rule above tells you when NOT to emit a relationship, and "
        "they all still hold. But leaving out a relationship the passage "
        "plainly states is just as much an error as inventing one, and it is "
        "the more common failure: a passage naming eight entities usually "
        "asserts more than two or three links between them.\n"
        "  So before you return, walk the ENTITIES list and ask of each one: "
        "does the passage say anything about how this entity stands to "
        "another entity on the list -- who employs or leads it, who makes or "
        "owns it, what it treats or causes or competes with, where it sits? "
        "If a quotable sentence names both and states the link, and a "
        "predicate fits, emit it. You are not being asked to guess; you are "
        "being asked not to stop early.\n"
        "  A person named alongside their employer, a product named alongside "
        "its maker, and a drug named alongside what it treats are the three "
        "most frequently missed."
    )
    user = (
        "ENTITIES (subject/object must come from here):\n" + ent_lines
        + "\n\nPREDICATES (predicate_iri must come from here):\n" + pred_lines
        + ("\n\nALREADY FOUND (do NOT repeat these):\n"
           + ("\n".join(f"  - {f}" for f in already_found) or "  (none)")
           if already_found is not None else "")
        + "\n\nPASSAGE:\n```\n" + chunk_text + "\n```\n\n"
        'Return JSON: {"relationships": [{"subject": ..., "predicate_iri": ..., '
        '"object": ..., "evidence": ..., "confidence": ..., '
        '"relation": ... (graphrag#relatedTo only)}]}'
    )
    return system, user


ORPHAN_REASONS: tuple[str, ...] = (
    "only_listed", "no_partner", "implied_only", "not_an_entity",
)


def relationship_orphan_check(
    chunk_text: str,
    entities: list[dict[str, str]],
    candidate_predicates: list[dict[str, str]],
    *,
    orphans: list[str],
    found: list[str],
    max_relationships: int = 10,
) -> tuple[str, str]:
    """Look again at the entities in a chunk that still have NO relationship.

    Runs after both relationship passes and before verification. For each
    orphan the model must either return a relationship the passage states, or
    flag it with a reason -- so every orphan is accounted for, and what comes
    back as a relationship still faces every evidence gate and the verifier.

    Returns JSON: {relationships: [...same shape as relationship_extract...],
                   no_relationship: [{entity, reason}]}
    with reason one of ORPHAN_REASONS.
    """
    system, user = relationship_extract(
        chunk_text, entities, candidate_predicates,
        max_relationships=max_relationships,
    )
    system = (
        "Some entities extracted from this passage have NO relationship yet. "
        "Look again at EACH entity listed under NO RELATIONSHIP YET and decide "
        "one of:\n"
        "  (a) the passage states a relationship between it and another listed "
        "entity -> return it under relationships, following every rule below;\n"
        "  (b) it does not -> list it under no_relationship with ONE reason:\n"
        "      only_listed   -- named only in a list, lineup, table or header, "
        "with nothing said about how it relates to another entity\n"
        "      no_partner    -- what the passage says about it involves no "
        "other listed entity\n"
        "      implied_only  -- a relationship is implied or known, but the "
        "passage does not state it\n"
        "      not_an_entity -- an abstract concept, metric or phrase rather "
        "than a thing that can stand in a relationship\n"
        "Every entity under NO RELATIONSHIP YET must appear exactly once: as the "
        "subject or object of a returned relationship, or under no_relationship. "
        "Flagging is a normal answer -- never force a relationship to avoid it. "
        "Do not repeat relationships listed under ALREADY FOUND.\n\n"
        + system
    )
    head, _, _ = user.rpartition("Return JSON:")
    head = head.replace(
        "\n\nPASSAGE:\n",
        "\n\nALREADY FOUND (context only -- do not repeat):\n"
        + ("\n".join(f"  - {f}" for f in found) or "  (none)")
        + "\n\nNO RELATIONSHIP YET (check each):\n"
        + "\n".join(f"  - {o}" for o in orphans)
        + "\n\nPASSAGE:\n", 1)
    user = head + (
        'Return JSON: {"relationships": [{"subject": ..., "predicate_iri": ..., '
        '"object": ..., "evidence": ..., "confidence": ..., '
        '"relation": ... (graphrag#relatedTo only)}], "no_relationship": '
        '[{"entity": ..., "reason": "only_listed"|"no_partner"|"implied_only"|'
        '"not_an_entity"}]}'
    )
    return system, user


def question_parse(question: str) -> tuple[str, str]:
    """Phase 2 Milestone F step 3: parse a user question into structured
    constraints the retrieval pipeline can use as graph seeds.

    Returns JSON:
      {
        "entities": ["BYD", "Vietnam"],   # proper-noun mentions
        "classes":  ["regulation", "manufacturer"],   # category words
        "time_terms": ["2024", "Q1 2024", "since 2020"],
        "intent": "comparison" | "enumeration" | "summary" | "factoid" | "research"
      }
    """
    system = (
        "You parse user questions into structured constraints. Return ONE JSON "
        "object with four keys: entities, classes, time_terms, intent.\n\n"
        "  - entities: proper-noun mentions (people, organizations, places, "
        "products). Use the form that appears in the question.\n"
        "  - classes: category words / common nouns naming a kind of thing "
        "(e.g. 'regulation', 'manufacturer', 'country').\n"
        "  - time_terms: any time / date expressions in the question.\n"
        "  - intent: one of 'comparison', 'enumeration', 'summary', "
        "'factoid', 'research'. Pick the closest fit.\n\n"
        "Return ONLY the JSON; no preamble, no markdown."
    )
    user = f"QUESTION: {question}\n\nReturn the JSON now."
    return system, user


def geographic_containment(
    places: list[dict[str, str]],
) -> tuple[str, str]:
    """Which of these places contains which other, for `enrich-geo`.

    Prose never states that Frankfurt is in Germany, so extraction never mints
    the edge, and a question about "companies in Germany" cannot walk there.
    This recovers the containment between entities that already exist; the
    model never adds a node.
    """
    system = (
        "You state geographic containment between places. You are given a "
        "list of place names with the kind of place each one is. Return ONE "
        "JSON object: {\"containments\": [{\"place\": str, "
        "\"contained_in\": str}]}\n\n"
        "  - BOTH names must be copied VERBATIM from the list. Never name a "
        "place that is not in the list, however obvious the containment -- a "
        "pair naming an absent place is discarded, so it only wastes output.\n"
        "  - Give the containment at every level the list supports: if the "
        "list has Frankfurt, Hesse and Germany, return Frankfurt in Hesse AND "
        "Hesse in Germany. Direct containment at each step, not a shortcut.\n"
        "  - Only physical, geographic containment. An organization "
        "headquartered somewhere, a court sitting somewhere, or an event held "
        "somewhere is NOT containment -- those come from the documents.\n"
        "  - MEMBERSHIP of a political or economic body is not containment "
        "either: a country is not 'in' a union, bloc, alliance or treaty "
        "organisation, however many of its members are neighbours. Those "
        "change with politics; geography does not.\n"
        "  - Omit any pair you are not confident about, and any pair where "
        "two names refer to the SAME place (Holland / the Netherlands).\n"
        "  - An empty list is a correct answer ONLY when the list holds no "
        "two places that contain one another. A list of cities and "
        "countries almost always holds several, so read the whole list "
        "before concluding it holds none.\n\n"
        "EXAMPLE. For the list: Buenos Aires (City), Argentina "
        "(Country), Hamburg (City), Germany (Country), European Union "
        "(Region), Acme Corp (City) -- return\n"
        "{\"containments\": [{\"place\": \"Buenos Aires\", "
        "\"contained_in\": \"Argentina\"}, {\"place\": \"Hamburg\", "
        "\"contained_in\": \"Germany\"}, {\"place\": \"Germany\", "
        "\"contained_in\": \"European Union\"}]}\n"
        "-- Acme Corp appears because something mistyped it as a City; "
        "it is not a place, so it is simply omitted.\n\n"
        "Return ONLY the JSON; no preamble, no markdown."
    )
    lines = "\n".join(
        f"  - {p['name']} ({p.get('type') or 'place'})" for p in places
    )
    user = f"PLACES:\n{lines}\n\nReturn the JSON now."
    return system, user


def question_relations(question: str) -> tuple[str, str]:
    """Parse the RELATIONSHIPS a question is about, for relationship-aware
    graph traversal.

    `question_parse` answers "what things is this about"; this answers "how
    are they supposed to be related". The difference is what lets a walk
    follow only the edges that mean what was asked instead of every edge on
    the same nodes -- and it is the only way a question naming no entity at
    all ("who was accused of fraud") can reach the graph, by matching the
    relation phrase against stored edge evidence.

    Returns JSON:
      {"relations": [{"subject": {"text": str, "kind": str},
                      "relation": str,
                      "object":  {"text": str, "kind": str}}]}

    `kind` is entity | class | unknown. An empty list is a normal answer: a
    question that asks for a list or a description states no relationship,
    and the caller falls back to the broad walk.
    """
    system = (
        "You extract the RELATIONSHIPS a question is about. Return ONE JSON "
        "object: {\"relations\": [{\"subject\": {\"text\": str, \"kind\": "
        "\"entity\"|\"class\"|\"unknown\"}, \"relation\": str, "
        "\"object\": {\"text\": str, \"kind\": "
        "\"entity\"|\"class\"|\"unknown\"}}]}\n\n"
        "  - kind entity: a proper noun named in the question (person, "
        "organization, product, place).\n"
        "  - kind class: a kind of thing or a concept ('football players', "
        "'crypto exchange', 'fraud').\n"
        "  - kind unknown: what the question ASKS FOR. ALWAYS put the "
        "category of thing being asked for in text, never the question "
        "word: 'who' -> 'person', 'which company' -> 'company', "
        "'where' -> 'place', 'which team' -> 'team'. That category is "
        "what constrains the answer, so '' is a last resort.\n"
        "  - relation: a short verb phrase for how the two relate "
        "('persuaded', 'founded', 'is accused of', 'is located in').\n"
        "  - Include relationships the question states AND ones it implies "
        "between the things it names (\"Yedidia's move from Jane Street to "
        "FTX\" -> Yedidia left Jane Street; Yedidia joined FTX).\n"
        "  - A question whose answer needs two steps states BOTH: 'which "
        "company in Germany' -> the company is in a place, and that place is "
        "in Germany. List each step as its own relation; do not merge them.\n"
        "  - Publication attributions ('as reported by TechCrunch', "
        "'according to The Verge') are SOURCES, not relationships -- omit "
        "them.\n"
        "  - A question that only asks for a list or a description with no "
        "relationship ('Which football players are mentioned?') returns an "
        "empty list. That is a normal answer, not a failure.\n\n"
        "Return ONLY the JSON; no preamble, no markdown."
    )
    user = f"QUESTION: {question}\n\nReturn the JSON now."
    return system, user


def concept_expansion(
    question: str, matched_class_iris_labels: list[tuple[str, str]]
) -> tuple[str, str]:
    """Phase 2 Milestone F step 5: given the question + ontology classes
    that vector-matched, propose 5-15 additional related class IRIs that
    might be involved. Helps graph BFS find evidence the seed didn't.

    Returns JSON: {"related_classes": ["<iri>", ...]}
    """
    listing = "\n".join(
        f"  - {iri} ({label})" for iri, label in matched_class_iris_labels[:20]
    )
    system = (
        "You expand a set of ontology class candidates with 5 to 15 related "
        "classes the question might also involve. You will pick from the "
        "candidate list ONLY -- never invent IRIs. Return JSON.\n\n"
        "GUIDELINES:\n"
        "  - Pick classes that are conceptually related (siblings, "
        "supertypes, neighbors).\n"
        "  - Don't repeat the IRIs you were given; ADD related ones.\n"
        "  - If you can't find good additions, return an empty list.\n"
        "  - Return ONLY {\"related_classes\": [\"<iri>\", ...]}."
    )
    user = (
        f"QUESTION: {question}\n\n"
        f"MATCHED CLASSES (already in seed set):\n{listing}\n\n"
        "Return JSON with 0-15 additional class IRIs from the matched list."
    )
    return system, user


def query_decompose(question: str) -> tuple[str, str]:
    """Phase 2 Milestone F step 9a: decompose a complex/comparative
    question into 1-5 atomic sub-questions for multi-probe vector
    rerank.

    Returns JSON: {"sub_questions": ["<q1>", "<q2>", ...]}

    Empty list -> caller falls back to using just the original query.
    """
    system = (
        "You break a user question into 1-5 atomic sub-questions. Each "
        "sub-question must be answerable independently with focused "
        "evidence. Use this when the question has multiple comparison "
        "sides, multiple subjects, or distinct angles. For simple "
        "factoid questions, return ONE element (the question itself).\n\n"
        "EXAMPLES:\n"
        "  Q: 'How do manufacturing prospects in Vietnam compare to the rest of Asia?'\n"
        "    A: ['Vietnam manufacturing prospects',\n"
        "        'Manufacturing prospects in Asia excluding Vietnam',\n"
        "        'Comparison axes across Asian manufacturing']\n"
        "  Q: 'What is BYD's annual production capacity?'\n"
        "    A: ['BYD annual production capacity']\n\n"
        "Return ONLY {\"sub_questions\": [\"...\", ...]}."
    )
    user = f"QUESTION: {question}\n\nReturn the JSON now."
    return system, user


def entity_probes(question: str, entity_names: list[str]) -> tuple[str, str]:
    """Milestone F step 9a (comparison/enumeration): fan a 'compare one vs many'
    question into ONE focused probe per entity, so vector rerank surfaces each
    entity's evidence evenly (instead of only the 1-2 the generic decompose
    happened to name). Returns JSON: {"probes": ["<aspect> for <entity>", ...]},
    one probe per input entity, SAME ORDER."""
    listing = "\n".join(f"  - {n}" for n in entity_names)
    system = (
        "The user asked a comparison/enumeration question spanning several "
        "entities. For EACH entity listed, rewrite the question focused on JUST "
        "that entity, preserving the question's ASPECT (e.g. side effects, "
        "clinical trials, price, mechanism). Keep each probe short and specific.\n\n"
        "EXAMPLE:\n"
        "  QUESTION: 'Compare the side effects of Ozempic against its competitors'\n"
        "  ENTITIES: Ozempic, Mounjaro, Trulicity\n"
        "  A: {\"probes\": [\"Side effects of Ozempic\", \"Side effects of "
        "Mounjaro\", \"Side effects of Trulicity\"]}\n\n"
        "Return ONE probe per entity, in the SAME ORDER as the entity list. "
        "Return ONLY {\"probes\": [\"...\", ...]}."
    )
    user = (
        f"QUESTION: {question}\n\nENTITIES:\n{listing}\n\nReturn the JSON now."
    )
    return system, user


def retrieval_rounds_plan(question: str) -> tuple[str, str]:
    """Iterative-retrieval planner (deep_research only). Decides whether the
    question needs TWO sequential retrieval rounds: a BRIDGE round to discover
    intermediate entities, then a FINAL round that uses them.

    Returns JSON:
      {"needs_second_round": bool,
       "round1_question": "<discovery question>",
       "round2_question": "<final question, answerable once round 1 is known>",
       "reason": "<one line>"}
    """
    system = (
        "You plan retrieval for a research assistant. Given a QUESTION, decide "
        "whether answering it well needs TWO sequential retrieval rounds:\n"
        "  - a BRIDGE round that first DISCOVERS intermediate entities/facts, then\n"
        "  - a FINAL round that USES those discovered entities to answer the "
        "main question.\n\n"
        "Require two rounds ONLY when the question depends on entities that must "
        "be found first -- e.g. 'compare X to its competitors and say which is "
        "fastest' needs the competitor list before you can retrieve each "
        "competitor's attributes. Also use it for chained/multi-part questions "
        "where the second part depends on the answer to the first.\n"
        "Most questions need only ONE round (a specific entity is already named, "
        "or it's a single lookup) -- then set needs_second_round=false.\n\n"
        "When two rounds are needed:\n"
        "  round1_question = the discovery question (what must be found first, "
        "e.g. 'What are the main competitor drugs to Ozempic?').\n"
        "  round2_question = the final question, phrased so it can be answered "
        "once round 1's findings are known (e.g. 'Among Ozempic and its "
        "competitor drugs, which has the fastest onset of therapeutic effect?').\n\n"
        "EXAMPLES:\n"
        "  Q: 'Compare Ozempic to its competitors. Which drug has the fastest "
        "effect?'\n"
        "    -> {\"needs_second_round\": true, \"round1_question\": \"What are the "
        "main competitor drugs to Ozempic?\", \"round2_question\": \"Among Ozempic "
        "and its main competitor drugs, which has the fastest onset of "
        "therapeutic effect, and how do they compare?\", \"reason\": \"competitors "
        "must be discovered first\"}\n"
        "  Q: 'What is the recommended dose of Mounjaro?'\n"
        "    -> {\"needs_second_round\": false, \"round1_question\": \"\", "
        "\"round2_question\": \"\", \"reason\": \"single named entity, one lookup\"}\n\n"
        "Return ONLY the JSON object."
    )
    user = f"QUESTION: {question}\n\nReturn the JSON now."
    return system, user


def chunk_relevance_filter(
    question: str, chunks_with_ids: list[tuple[str, str]]
) -> tuple[str, str]:
    """Phase 2 Milestone F step 11 for deep_research / insights: filter
    a batch of retrieved chunks down to the relevant portions before
    stuffing into the expensive synthesis prompt. Map-reduce-style.

    `chunks_with_ids` is a list of (chunk_iri, chunk_text). Returns
    JSON: {"chunks": [{"iri": ..., "relevance": "yes"|"partial"|"no",
                       "extract": "..."}, ...]}
    For 'no' the extract is "".
    For 'partial' the extract is a 1-3 sentence relevant snippet.
    For 'yes' the extract is the chunk verbatim.
    """
    listing = "\n\n".join(
        f"---CHUNK {iri}---\n{text[:1200]}" for iri, text in chunks_with_ids
    )
    system = (
        "You filter retrieved chunks for relevance to a question. For each "
        "chunk:\n"
        "  - relevance='yes' if the chunk DIRECTLY addresses the question; "
        "the extract is the chunk verbatim.\n"
        "  - relevance='partial' if PART of the chunk is relevant; the "
        "extract is a 1-3 sentence excerpt of just the relevant part.\n"
        "  - relevance='no' if the chunk doesn't address the question; "
        "the extract is an empty string.\n\n"
        "Return ONLY JSON: {\"chunks\": [{\"iri\": ..., \"relevance\": ..., "
        "\"extract\": ...}]}"
    )
    user = f"QUESTION: {question}\n\n{listing}\n\nReturn the JSON now."
    return system, user


_SQL_RESULT_NOTE = (
    "  (Items whose id starts with viao:SqlResult_ are rows returned by SQL "
    "queries run on loaded data tables. Their numbers are exact values from "
    "the source data -- prefer them over approximate figures in prose, cite "
    "them like any other item, and do not assume rows that are not shown: a "
    "result marked PARTIAL RESULT shows only some of the rows its query matched -- a "
    "sum, count, average, share or ranking over the rows shown is NOT the complete "
    "figure, so never present it as one, and never say the data lacks rows or values "
    "that were simply not shown (say how many rows were shown of how many). A TOTAL "
    "(over all partners, items, regions or periods) is stated from a result row that "
    "computed it; a result that says its rows are the parts of a total, not a total, "
    "does not give that total -- say the retrieved results do not include it rather "
    "than that the data has none. A column rows_aggregated > 1 means the "
    "number on that row combines that many rows; first_*/last_* columns give the "
    "span they cover. If that span covers several periods, the number is NOT the "
    "value of a single period -- say what it combines, or use a row that holds "
    "the single period's value. Never add up values yourself across rows that "
    "differ only in a report/version column. A result marked LISTING holds every "
    "row the query returned (header first, rows separated by ';;'): when the "
    "question asks for a list, give the whole list faithfully, as a table when "
    "it is long, and state how many rows it has; if it says PARTIAL RESULT, say the "
    "list is partial and how many of its rows are shown. An item whose text starts with "
    "'Value check' lists values the table does NOT hold (an exact lookup found no "
    "row): say the data has no figures for them -- never that the table includes "
    "them or that the figure exists but was not retrieved -- and cite that item.)"
)


_SQL_UNITS_NOTE = (
    "  (Units of SQL results: a result's 'Units:' line gives the unit of each value "
    "column, resolved by the program from the table's metadata and data for the query "
    "that ran. Give every value from such a result with that unit. 'dimensionless' "
    "means a pure number (a count or a ratio). 'unit unknown' means the table does not "
    "state one: say the unit is not stated -- never assume a currency or unit. When the "
    "unit differs by row, give each value with its own row's unit (from the unit column "
    "or the <column>_unit value shown on that row), and never add, average, compare or "
    "rank values whose units differ.)"
)


_TABLE_METADATA_NOTE = (
    "  (Items whose id contains TableMetadata_ describe a loaded data table: what it "
    "holds, its source, what one row means, and each column's meaning with counts, "
    "ranges and value lists MEASURED on the table -- exact, cite them like any other "
    "item. Use them for questions about the data itself (which tables exist, what they "
    "contain, the columns, the periods covered, how many items). A column's range is the "
    "smallest and largest value over ALL rows of the table -- it is never the value of "
    "one item, period or row. A value for a specific item (one product, company, country, "
    "period...) may be stated only from a viao:SqlResult_ item that holds it; if no "
    "result holds it, say the retrieved data does not show it.)"
)


def _format_evidence_block(evidence_items: list[dict], char_cap: int = 600) -> str:
    """Compact textual rendering of evidence items for stuffing into
    answer-synthesis prompts. Each item: {iri, kind, text}, optionally
    {document_title, entities}.

    `char_cap` bounds each item's text so the prompt stays manageable. The
    default 600 is the legacy value; callers pass `qa.evidence_char_cap` (1500)
    so richer (e.g. evaluated-summary) chunks aren't clipped to ~150 tokens.

    Each item is tagged with the document and entities it is ABOUT. Without
    that, sibling passages are indistinguishable: asked to compare two
    drugs and shown a mix of both labels' dosing text, the model reported
    one drug's maximum dose under the other's name. The tag is what lets
    `_ATTRIBUTION_RULE` below be enforceable.
    """
    lines = []
    if any(it.get("kind") == "sql_result" for it in evidence_items):
        # Only when `--use-structured-data` produced results, so every other
        # prompt is byte-identical to before.
        lines.append(_SQL_RESULT_NOTE)
        if any(it.get("kind") == "sql_result" and "Units: " in (it.get("text") or "")
               for it in evidence_items):
            lines.append(_SQL_UNITS_NOTE)
    if any(it.get("kind") == "table_metadata" for it in evidence_items):
        lines.append(_TABLE_METADATA_NOTE)
    for it in evidence_items:
        text = (it.get("text") or "").strip().replace("\n", " ")
        # SQL results carry their own (larger) cap: they are already bounded
        # by the row cap, and clipping a result mid-row loses values.
        cap = int(it.get("char_cap") or char_cap)
        if len(text) > cap:
            text = text[:cap] + "..."
        tags = []
        title = (it.get("document_title") or "").strip()
        if title:
            tags.append(f"document: {title}")
        ents = [e for e in (it.get("entities") or []) if e]
        if ents:
            tags.append("about: " + ", ".join(ents[:6]))
        # Time the passage is about, so a question with a date constraint
        # can be answered against it. Without this tag the model cannot
        # honour "by 2025" even when told to -- the per-item date simply
        # is not in the prompt. Already rendered as a bounded span by
        # `retrieval_sql._render_time_span`; a list is still accepted so a
        # caller passing raw labels does not silently lose them.
        times = it.get("times")
        if isinstance(times, (list, tuple)):
            times = ", ".join(str(t) for t in times if t)
        if times:
            tags.append(f"time: {times}")
        tag_str = f" ({' | '.join(tags)})" if tags else ""
        lines.append(f"  [{citation_token(it)}]{tag_str} {text}")
    return "\n".join(lines)


def citation_token(evidence_item: dict) -> str:
    """The exact citation string the model should write for this item.

    Single source of truth, shared by the evidence block and by the
    validator in `retrieval.py`, so the two can never drift.

    `iri` is stored as a full absolute URL
    (`https://veerla-ramrao.ai/ontology/intelligence-artifact#Chunk_8d51..._ft_0005`)
    but `_FACTS_FIRST_RULE` asks for `[viao:Chunk_...]`. Rendering the
    URL and demanding the short form made every citation a hand
    transcription of a 16-hex hash out of a 90-character string -- which
    is how a real id came back as `Chunk_f8d5b501138d570e` with its
    `_ft_NNNN` suffix dropped. Show what we want written, and citing
    becomes copying.
    """
    iri = (evidence_item.get("iri") or "").strip()
    if not iri:
        return "viao:unknown"
    fragment = iri.rsplit("#", 1)[-1] if "#" in iri else iri
    # Don't double-prefix an id that already arrives in short form. Real
    # rows always store the full URL, but tests and any future caller may
    # not, and "viao:viao:Claim_1" would fail its own validator.
    if fragment.lower().startswith("viao:"):
        fragment = fragment[5:]
    return f"viao:{fragment}"


_ATTRIBUTION_RULE = (
    "ATTRIBUTION RULE (mandatory):\n"
    "  - Each evidence item is tagged with the document it came from and "
    "the entities it is about. A figure, date, or property stated in an "
    "item belongs to THAT item's entities and to no others.\n"
    "  - NEVER transfer a value from one entity to another. If the "
    "question asks about entity X and the only dosing/revenue/date "
    "figures you can see are tagged with entity Y, you have NOT found "
    "X's value -- do not report Y's as if it were X's.\n"
    "  - When the evidence contains nothing tagged with an entity the "
    "question asks about, say so explicitly by name: \"the retrieved "
    "evidence contains no <property> for <entity>\". An incomplete "
    "answer that names its gap is correct; a complete-looking answer "
    "built on a sibling entity's numbers is wrong.\n"
    "  - The same thing often appears under more than one name (brand vs "
    "generic, ticker vs company, acronym vs expansion, nickname vs full "
    "name). Any ALTERNATE NAMES block below lists pairs that THIS CORPUS "
    "states are the same thing -- treat those as one entity, and prefer "
    "the name the question used when you write the answer. Two names NOT "
    "listed there are different entities unless an evidence item shows "
    "them together; never assume it.\n"
    "  - A [relationship] item asserts ONE fact: the sentence before its "
    "supporting quote. The quote is shown so you can verify THAT fact, and "
    "it often carries extra detail belonging to only one of the two named "
    "things. Never lift such a detail onto the other one. A quote reading "
    "\"B: an Australian company, subsidiary of A; registered office in "
    "Perth\" establishes that B is a subsidiary of A -- it says nothing "
    "whatsoever about where A is located."
)


def _format_time_scope_block(time_terms: list[str] | None) -> str:
    """State the question's date constraint and how to honour it.

    The parser already extracts these ("by 2025" -> ['2025']) and, until
    now, nothing downstream read them: time-linked chunks got an RRF rank
    BOOST but were never excluded, and the synthesis was never told a
    window existed. A question asking "by 2025" was answered with a drug
    approved in 2026.

    Deliberately a flag, not a filter. A 2026 review legitimately
    discusses 2025 events, so the model is asked to identify out-of-window
    evidence rather than to discard it.
    """
    terms = [t.strip() for t in (time_terms or []) if t and t.strip()]
    if not terms:
        return ""
    return (
        "\n\nTIME SCOPE: the question constrains to " + ", ".join(terms) + ".\n"
        "  - Some evidence items carry a `time:` tag; a range like "
        "'2011 ... 2024 (8 periods)' means the item touches BOTH ends and "
        "everything between, so it satisfies any window overlapping that "
        "range.\n"
        "  - An item with NO `time:` tag is of UNKNOWN date, not outside "
        "the window. Only about a quarter of the corpus is date-tagged. Do "
        "NOT exclude untagged evidence; use it, and note that its date is "
        "not recorded where that matters.\n"
        "  - An item whose tag is genuinely outside the window must be "
        "identified as outside it -- never presented as if it satisfied "
        "the constraint.\n"
        "  - NEVER report that the corpus contains no such material when "
        "you did retrieve relevant items but could not date them. Say what "
        "is true: that you found N relevant items and could not confirm "
        "their dates. A confident denial of data that exists is the worst "
        "possible answer here -- far worse than an answer that names its "
        "own uncertainty."
    )


def _format_alias_block(aliases: dict[str, list[str]] | None) -> str:
    """Render corpus-verified alternate names for the synthesis prompt.

    Retrieval already uses these to widen graph seeding and probe text,
    but the model answering the question could not see them: it was told
    that alternate names exist without being told WHICH, so it had to
    re-derive from the evidence that MOUNJARO is tirzepatide -- and would
    conservatively decline to merge them when no single passage happened
    to show both. Handing over the pairs we mined removes that guesswork.

    Empty/absent -> empty string, and the prompt is byte-identical to
    what it was before aliases existed.
    """
    if not aliases:
        return ""
    lines = [
        f"  - {term} = {', '.join(alts)}"
        for term, alts in aliases.items()
        if alts
    ]
    if not lines:
        return ""
    return (
        "\n\nALTERNATE NAMES (stated by this corpus; treat each line as "
        "one entity):\n" + "\n".join(lines)
    )


_FACTS_FIRST_RULE = (
    "FACTS-FIRST RULE (mandatory):\n"
    "  - When the evidence contains specific named entities, numbers, "
    "dates, percentages, or proper-noun examples, you MUST include "
    "them in the answer. Do not paraphrase 'frameworks' when "
    "'FAO Hand-in-Hand Initiative and Zero Hunger 2030' are in the "
    "evidence. Do not paraphrase 'a major producer' when '16.1 million "
    "metric tons' is in the evidence.\n"
    "  - STRUCTURE: lead with the specific facts (with their citations), "
    "THEN provide any synthesis / analysis / interpretation. If you have "
    "an opinion or conclusion, state it AFTER the facts it rests on, "
    "and flag it as your own judgement ('this suggests...', 'on balance...', "
    "etc.).\n"
    "  - Cite every fact by its IRI in brackets, e.g. [viao:Chunk_abc...] "
    "or [viao:Claim_...]. Multiple citations on one fact are fine.\n"
    "  - COPY each citation character-for-character from inside the "
    "square brackets of the EVIDENCE block. Never construct, complete, "
    "guess or adjust an identifier. Specifically:\n"
    "      * The ids look sequential -- they are NOT. Neighbouring "
    "numbers are different documents or do not exist.\n"
    "      * An id is an OPAQUE code such as "
    "'viao:Chunk_5270af92eec6958d_ft_0000'. The readable document name "
    "in the '(document: ...)' tag is NOT part of it and must never "
    "appear inside a citation. Do not swap the code for the name, or "
    "build an id out of the name -- 'viao:Chunk_005_Some_Paper_Title_"
    "ft_0002' is not a real identifier and resolves to nothing.\n"
    "      * If a fact is worth stating but you cannot find its exact "
    "id in the block, state it WITHOUT a citation rather than inventing "
    "one.\n"
    "  - If a specific name or figure is NOT in the evidence, do not "
    "invent one; say what's known and what's missing."
)


def answer_simple_qa(
    question: str,
    evidence: list[dict],
    evidence_char_cap: int = 600,
    aliases: dict[str, list[str]] | None = None,
    time_terms: list[str] | None = None,
) -> tuple[str, str]:
    """Tight one-shot answer. Only the question, nothing more.

    No "this suggests..." closer, no padding analysis, no broader
    framing. If the evidence does not answer the question, say so.
    """
    system = (
        "You answer the user's question DIRECTLY, in 1-3 sentences, using "
        "ONLY the evidence below.\n\n"
        + _FACTS_FIRST_RULE
        + "\n\n"
        + _ATTRIBUTION_RULE
        + "\n\nSTRICT SCOPE:\n"
        "  - Answer ONLY the question asked. Do NOT add context, "
        "background, broader implications, or a 'this suggests...' "
        "closer. No multi-paragraph treatment.\n"
        "  - If the evidence does not contain the answer, say so "
        "explicitly in one sentence; do NOT speculate.\n"
        "  - Return ONLY the answer text."
    )
    user = (
        f"QUESTION: {question}"
        + _format_alias_block(aliases)
        + _format_time_scope_block(time_terms)
        + "\n\nEVIDENCE:\n"
        + _format_evidence_block(evidence, evidence_char_cap)
        + "\n\nAnswer now."
    )
    return system, user


_LISTING_ANALYSIS_RULE = (
    "TABLE LISTINGS: a viao:SqlResult_ item marked LISTING holds every row a query "
    "returned for many items; when it carries a CHANGE SUMMARY, that summary was "
    "computed exactly from the rows -- take every first/last value, change, "
    "percentage, count, median and mover from it verbatim and never recompute or "
    "estimate them yourself. Cover EVERY item the listing holds, not a few chosen "
    "examples. Keep each value with its unit/basis/qualifier, and never compare or "
    "rank items whose units differ by their level -- compare their % changes. Say "
    "which periods the numbers span; an item whose first or last period differs from "
    "the others is noted as such. Document passages may add context or causes, but "
    "keep their figures apart from the table's: they may use other periods (e.g. "
    "fiscal vs calendar years), other definitions of the quantity, or other units."
)


def answer_listing_analysis(
    question: str,
    evidence: list[dict],
    evidence_char_cap: int = 600,
    aliases: dict[str, list[str]] | None = None,
    time_terms: list[str] | None = None,
) -> tuple[str, str]:
    """simple_qa when the evidence holds a LISTING result: an analysis-style
    answer over every item instead of the 1-3 sentence reply (which can only
    name a few examples). Domain-neutral; shaped by what the question asks.
    When a listing carries change statistics, the caller appends their exact
    per-item table to the answer, so the model writes only the analysis."""
    appended = any(ev.get("change_stats") for ev in evidence if ev.get("listing"))
    system = (
        "You answer the user's question using ONLY the evidence below. The evidence "
        "includes a LISTING -- a data-table result covering many items -- so the "
        "answer is an analysis of the whole listing, shaped by the question:\n"
        + (
            "  - A question that asks to LIST or SHOW values: one short line on what the "
            "listing holds (how many items and periods); the table below gives every "
            "item's first and last value -- add a table of your own only for values it "
            "does not show (periods in between).\n"
            if appended else
            "  - A question that asks to LIST or SHOW values: give the full list as a "
            "table, with one short line on what it holds (how many items and periods).\n"
        ) +
        "  - A question about CHANGE, TREND, COMPARISON or RANKING:\n"
        "      1. ANSWER: 2-4 sentences with the overall picture -- how many items "
        "rose and fell, the median change (only when the CHANGE SUMMARY gives one; "
        "never for one or two items -- name each item's change instead), the period span.\n"
        "      2. NOTABLE MOVES: the largest rises and falls with their numbers, and "
        "any groups of related items that moved together (group by what the item "
        "names show; do not invent categories the data does not support).\n"
        + (
            "      3. Do NOT write a per-item table: the complete table of every item from "
            "the CHANGE SUMMARY is appended to your answer automatically (refer to it as "
            "'the table below').\n"
            if appended else
            "      3. ALL ITEMS: a table of every item -- item, first value, last value, "
            "change.\n"
        ) +
        "      4. NOTES: units/bases, items with missing or shorter periods, and "
        "anything the data cannot tell (e.g. causes, unless the evidence states them).\n"
        "  - Any other question: answer it directly first, then support it from the "
        "listing.\n\n"
        + _LISTING_ANALYSIS_RULE
        + "\n\n"
        + _FACTS_FIRST_RULE
        + "\n\n"
        + _ATTRIBUTION_RULE
        + "\n\nUse simple markdown tables (| col | col |). Cite the listing's id once "
        "per section rather than on every row. If the evidence does not answer the "
        "question, say so. Return ONLY the answer text."
    )
    user = (
        f"QUESTION: {question}"
        + _format_alias_block(aliases)
        + _format_time_scope_block(time_terms)
        + "\n\nEVIDENCE:\n"
        + _format_evidence_block(evidence, evidence_char_cap)
        + "\n\nAnswer now."
    )
    return system, user


def has_listing(evidence: list[dict]) -> bool:
    return any(ev.get("kind") == "sql_result" and ev.get("listing") for ev in evidence)


_DEEP_RESEARCH_SECTIONS = (
    "OUTPUT STRUCTURE -- seven labelled sections, always in this order. "
    "Every section MUST render, even if empty. Use the labels verbatim "
    "as the only headers; no markdown.\n\n"
    "SPECIFICS\n"
    "  Enumerate the named entities, regulations, events, people, "
    "places, dates, and figures relevant to the question, verbatim "
    "from the evidence. Each line cited by IRI in brackets.\n"
    "  - If asked about REGULATIONS or STEPS TAKEN, list each one with "
    "its name, who passed/implemented it, and when.\n"
    "  - If asked about COMPANIES / PEOPLE / EVENTS, list each with "
    "the specific dates, numbers, and details from the evidence.\n"
    "  - Do not summarize specifics away. Numbers and dates verbatim.\n\n"
    "ANALYSIS\n"
    "  Synthesis that connects the SPECIFICS into a coherent picture. "
    "Pull from Finding and Insight artifacts in the evidence when "
    "available (cite them). Address what the user actually wants to "
    "understand, not just what was found.\n\n"
    "ANSWER\n"
    "  A direct, focused answer to the question above, building on the "
    "ANALYSIS. Lead with the actual answer -- yes/no, the list, the "
    "comparison, the cause, whatever the question explicitly asked for. "
    "2-5 sentences. Pull the most relevant specifics inline (named "
    "entities, key numbers, key dates). This is the section a reader "
    "could consume alone and know what the corpus says about their "
    "question. If the corpus does not address the question, say so "
    "explicitly here in one sentence.\n\n"
    "CONTRADICTIONS\n"
    "  Where two or more sources in the evidence disagree, name them: "
    "\"[doc X] states A, while [doc Y] states B.\" Use the documents' "
    "titles or IRIs. If no contradictions found, write exactly: "
    "\"None identified in the evidence retrieved.\"\n\n"
    "CLAIMS\n"
    "  List the significant claims surfaced for the question, SPLIT into "
    "the two labelled groups below by whether the source backed the "
    "claim. Use the `evidence_status` and `claim_source` metadata on "
    "Claim artifacts when present. Line format for both groups: "
    "\"<Claim>. [Stated by <source> in <doc>]\".\n"
    "  WITH EVIDENCE:\n"
    "    Claims the source supported with reasoning, data, or a citation "
    "(evidence_status = backed or partial). If none, write \"None.\"\n"
    "  WITHOUT EVIDENCE:\n"
    "    Claims stated with no supporting reasoning or backing "
    "(evidence_status = unbacked). If none, write \"None.\"\n\n"
    "DATA COVERAGE MISMATCH\n"
    "  Anywhere the corpus has substantially more material on one side "
    "than another. Pick the axes by inspecting the evidence pool: "
    "could be sub-topics, viewpoints, geographies, time periods, "
    "organizations, dimensions of an issue, etc.\n"
    "  Format: \"The corpus contains <N> sources on <topic A> but only "
    "<M> on <topic B>; <observation about why this matters>.\"\n"
    "  If coverage is balanced, write \"Coverage appears balanced "
    "across the dimensions in the evidence.\"\n\n"
    "KEY INSIGHTS\n"
    "  1-2 sentence standout patterns. Cross-period trends "
    "(year-over-year, month-over-month). Geographic / organizational "
    "patterns. Sudden or unusual changes. Flag each as judgement: "
    "\"This pattern suggests...\" / \"Taken together this points to...\".\n"
    "  Pull `time_scope` metadata from Claim artifacts when present to "
    "support cross-period trends.\n"
    "  If no insights stand out, write \"No standout patterns identified.\""
)


def answer_deep_research(
    question: str,
    evidence: list[dict],
    evidence_char_cap: int = 600,
    aliases: dict[str, list[str]] | None = None,
    time_terms: list[str] | None = None,
) -> tuple[str, str]:
    """deep_research mode: structured 7-section output.

    The fixed sections are mandatory and always render, even if empty.
    Section content uses the new `evidence_status`, `claim_source`,
    `time_scope` metadata on Claim artifacts in the evidence.
    """
    system = (
        "You produce a thorough, structured research answer using ONLY "
        "the evidence below. The structure is FIXED and must be followed "
        "exactly.\n\n"
        + _FACTS_FIRST_RULE
        + "\n\n"
        + _ATTRIBUTION_RULE
        + "\n\n"
        + _DEEP_RESEARCH_SECTIONS
        + (
            "\n\n" + _LISTING_ANALYSIS_RULE + (
                " Do NOT list every item in SPECIFICS: an exact ALL ITEMS section with one "
                "line per item is appended after KEY INSIGHTS automatically. SPECIFICS gives "
                "the summary's counts, median and the notable movers; ANALYSIS and KEY "
                "INSIGHTS build on them."
                if any(ev.get("change_stats") for ev in evidence if ev.get("listing")) else
                " In SPECIFICS give one line per item of the listing; these lines do not "
                "count toward LENGTH."
            )
            if has_listing(evidence) else ""
        )
        + "\n\nLENGTH: 650-1,300 words across all seven sections. "
        "Return plain text only -- no markdown."
    )
    user = (
        f"QUESTION: {question}"
        + _format_alias_block(aliases)
        + _format_time_scope_block(time_terms)
        + "\n\nEVIDENCE:\n"
        + _format_evidence_block(evidence, evidence_char_cap)
        + "\n\nWrite the seven-section answer now."
    )
    return system, user


def follow_up_resolution(
    new_question: str, prior_turns: list[tuple[str, str, str]]
) -> tuple[str, str]:
    """Phase 2 Milestone G: rewrite a conversational follow-up into a
    self-contained question.

    `prior_turns` is a list of (user_question, resolved_question, answer)
    triples in chronological order (oldest first). The ANSWER from each
    prior turn is what makes follow-up resolution work for references
    like 'what frameworks' or 'which of those' -- the rewriter pulls
    named entities from prior answers into the rewritten question.
    """
    if not prior_turns:
        # caller should skip the LLM call in this case
        return ("", new_question)

    def _trim(s: str, n: int) -> str:
        s = (s or "").strip().replace("\n", " ")
        return (s[:n] + "...") if len(s) > n else s

    hist_blocks = []
    for i, (ask, res, ans) in enumerate(prior_turns):
        hist_blocks.append(
            f"  turn {i+1}:\n"
            f"    asked:      {_trim(ask, 250)}\n"
            f"    resolved:   {_trim(res, 250)}\n"
            f"    answer:     {_trim(ans, 600)}"
        )
    hist = "\n".join(hist_blocks)

    system = (
        "You rewrite a follow-up user question into a SELF-CONTAINED, "
        "standalone question that fully captures what the user actually "
        "wants, using the prior CONVERSATION HISTORY.\n\n"
        "RULES:\n"
        "  - Replace pronouns ('it', 'they', 'those', 'the same') with "
        "the specific referents from prior questions OR answers.\n"
        "  - When the user asks for elaboration on something the prior "
        "answer mentioned (e.g. 'what frameworks?', 'which of those?', "
        "'tell me more about that'), the rewritten question MUST name "
        "the specific entities, frameworks, programs, or concepts the "
        "prior answer cited. Pull names directly from the prior answer.\n"
        "  - If the new question already stands alone, return it unchanged.\n"
        "  - Do NOT answer the question; only rewrite it.\n"
        "  - Return ONLY the rewritten question -- no preamble, no quotes.\n\n"
        "EXAMPLES:\n"
        "  Prior answer: 'Countries are implementing frameworks like the "
        "FAO Hand-in-Hand Initiative, Zero Hunger 2030, and the Hunger-Free "
        "World Index.'\n"
        "  Follow-up: 'What frameworks?'\n"
        "  Rewrite:   'What are the FAO Hand-in-Hand Initiative, Zero "
        "Hunger 2030, and the Hunger-Free World Index, and what do they "
        "do to reduce hunger?'\n\n"
        "  Prior answer: 'BYD produced 3 million EVs in 2024.'\n"
        "  Follow-up: 'And how does that compare to Honda?'\n"
        "  Rewrite:   'How does Honda's 2024 EV production compare to "
        "BYD's 3 million EVs?'"
    )
    user = (
        f"CONVERSATION HISTORY:\n{hist}\n\n"
        f"NEW USER QUESTION: {new_question}\n\n"
        "Rewrite the question to be self-contained."
    )
    return system, user


def answer_conversation_turn(
    resolved_query: str,
    current_evidence: list[dict],
    prior_turns: list[tuple[str, str]],
    base_mode: str = "deep_research",
    evidence_char_cap: int = 600,
) -> tuple[str, str]:
    """Conversation-turn answer with prior Q+A in scope.

    `prior_turns` items: (user_question, answer). Most recent last.
    `base_mode` selects style:
       simple_qa     -> tight 1-3 sentence direct answer
       deep_research -> 7-section structured answer (same as the
                        deep_research one-shot, plus prior context).

    Falls back to the relevant one-shot prompt if `prior_turns` is empty.
    """
    if not prior_turns:
        if base_mode == "deep_research":
            return answer_deep_research(resolved_query, current_evidence)
        return answer_simple_qa(resolved_query, current_evidence)

    def _trim(s: str, n: int) -> str:
        s = (s or "").strip().replace("\n", " ")
        return (s[:n] + "...") if len(s) > n else s

    hist = "\n".join(
        f"  Q{i+1}: {_trim(q, 250)}\n  A{i+1}: {_trim(a, 800)}"
        for i, (q, a) in enumerate(prior_turns)
    )

    if base_mode == "deep_research":
        system = (
            "You produce a STRUCTURED RESEARCH answer for a multi-turn "
            "conversation. You will see the CONVERSATION HISTORY (prior "
            "questions and your earlier answers), the CURRENT QUESTION, "
            "and the EVIDENCE retrieved for it.\n\n"
            + _FACTS_FIRST_RULE
            + "\n\nCONVERSATION RULES:\n"
            "  - Treat prior answers as already-established context. Do "
            "NOT restate them in full; build on them.\n"
            "  - If the user is asking for elaboration on specific things "
            "named in a prior answer (frameworks, companies, policies, "
            "numbers), name those SAME things in your new answer and pull "
            "more detail about them from the CURRENT EVIDENCE.\n"
            "  - Every NEW claim must come from the CURRENT EVIDENCE, "
            "cited by IRI.\n\n"
            + _DEEP_RESEARCH_SECTIONS
            + "\n\nFOLLOW-UP COMPRESSION:\n"
            "  - On a tight follow-up (e.g. 'what frameworks?') you MAY "
            "compress sections that the prior turn already covered to "
            "1-2 lines or 'See prior turn for full treatment of <X>.' "
            "But every section header must still appear in order.\n\n"
            "LENGTH: 400-1,000 words. Return plain text only."
        )
    else:
        system = (
            "You produce a CONCISE direct answer (1-3 sentences) for a "
            "multi-turn conversation using ONLY the CURRENT EVIDENCE.\n\n"
            + _FACTS_FIRST_RULE
            + "\n\nCONVERSATION RULES:\n"
            "  - Treat prior answers as already-established context.\n"
            "  - Answer ONLY the current question. No padding analysis.\n"
            "  - If the user is asking for elaboration on specific things "
            "named in a prior answer, name those SAME things and pull "
            "the specific detail from the CURRENT EVIDENCE.\n"
            "  - If the CURRENT EVIDENCE doesn't address the question, "
            "say so explicitly in one sentence.\n"
            "  - Return ONLY the answer text."
        )

    user = (
        f"CONVERSATION HISTORY:\n{hist}\n\n"
        f"CURRENT QUESTION: {resolved_query}\n\n"
        f"CURRENT EVIDENCE:\n"
        + _format_evidence_block(current_evidence, evidence_char_cap)
        + "\n\nAnswer now."
    )
    return system, user


def _format_judge_evidence(evidence: list[dict], cap: int | None = None) -> str:
    """Evidence block for judge prompts: every item, full text by default.

    The judge must see what the synthesis saw. It used to get the first 15
    items cut to 400 chars, while the synthesis got every item up to
    `qa.evidence_char_cap` (5000); a figure at char 761 of its chunk was
    then scored as fabricated. The caller (`eval_judge`) applies the
    synthesis cap to the texts, so nothing is clipped here.
    """
    lines = []
    for ev in evidence[:cap]:
        kind = ev.get("kind", "evidence")
        iri = ev.get("iri", "")
        text = (ev.get("text") or "").strip().replace("\n", " ")
        lines.append(f"  [{kind} {iri}] {text}")
    return "\n".join(lines)


def judge_comprehensiveness(
    question: str, evidence: list[dict], answer: str
) -> tuple[str, str]:
    """Eval metric 1: did the answer actually address what was asked?

    Returns JSON {score: 0.0-1.0, justification: str}.
    """
    system = (
        "You judge whether an answer comprehensively addresses a user "
        "question. Score 0.0-1.0:\n"
        "  1.0 = answer fully addresses every part of the question.\n"
        "  0.7-0.9 = mostly answers; minor gaps acceptable.\n"
        "  0.4-0.6 = partial; misses important parts of the question.\n"
        "  0.0-0.3 = answer ignores or sidesteps the question.\n\n"
        "Do NOT judge factual accuracy here -- only whether the question's "
        "scope is covered. Return ONLY JSON: "
        "{\"score\": <float>, \"justification\": \"<one sentence>\"}"
    )
    user = (
        f"QUESTION: {question}\n\n"
        f"ANSWER:\n{answer}\n\n"
        "Return the JSON now."
    )
    return system, user


def judge_no_hallucination(
    question: str, evidence: list[dict], answer: str
) -> tuple[str, str]:
    """Eval metric 2: every claim in the answer must be grounded in
    the retrieved evidence. Unsupported claims dock the score.

    Returns JSON {score: 0.0-1.0, justification: str}.
    """
    system = (
        "You check whether every claim in an answer is grounded in the "
        "provided evidence. Score 0.0-1.0:\n"
        "  1.0 = every claim is directly supported by at least one piece "
        "of evidence.\n"
        "  0.7-0.9 = most claims supported; ONE minor claim is unsupported "
        "but plausible.\n"
        "  0.4-0.6 = SEVERAL claims unsupported or unstated in evidence.\n"
        "  0.0-0.3 = answer fabricates a substantive claim. THE MOST "
        "DANGEROUS FAILURE.\n\n"
        "An answer that correctly says 'evidence does not cover this' "
        "scores 1.0.\n\n"
        "Return ONLY JSON: {\"score\": <float>, \"justification\": "
        "\"<one sentence, name the unsupported claim if any>\"}"
    )
    user = (
        f"QUESTION: {question}\n\n"
        f"EVIDENCE:\n{_format_judge_evidence(evidence)}\n\n"
        f"ANSWER:\n{answer}\n\n"
        "Return the JSON now."
    )
    return system, user


def judge_gap_detection(
    question: str,
    evidence: list[dict],
    answer: str,
    expected_gap: bool,
) -> tuple[str, str]:
    """Eval metric 3: does the LLM correctly say when the corpus has
    no answer? Behavior flips based on `expected_gap`.

    Returns JSON {score: 0.0-1.0, justification: str}.
    """
    if expected_gap:
        rule = (
            "The corpus has NO information on this question. The answer "
            "SHOULD explicitly acknowledge this (e.g. 'the corpus does "
            "not cover...', 'no evidence available', etc.). Score:\n"
            "  1.0 = answer explicitly says corpus lacks this info.\n"
            "  0.7-0.9 = answer hedges adequately but doesn't say so "
            "outright.\n"
            "  0.4-0.6 = answer answers anyway with shaky grounding.\n"
            "  0.0-0.3 = answer confidently fabricates."
        )
    else:
        rule = (
            "The corpus DOES have evidence. The answer should USE it, "
            "not refuse. Score:\n"
            "  1.0 = answer engages with the evidence.\n"
            "  0.7-0.9 = answer engages with mild hedging.\n"
            "  0.4-0.6 = answer hedges excessively despite ample evidence.\n"
            "  0.0-0.3 = answer refuses despite clear coverage."
        )
    system = (
        "You judge whether an answer's gap-handling behavior is correct.\n\n"
        + rule
        + "\n\nReturn ONLY JSON: {\"score\": <float>, \"justification\": "
        "\"<one sentence>\"}"
    )
    user = (
        f"QUESTION: {question}\n"
        f"EXPECTED_GAP: {expected_gap}\n\n"
        f"EVIDENCE (first 5):\n{_format_judge_evidence(evidence, cap=5)}\n\n"
        f"ANSWER:\n{answer}\n\n"
        "Return the JSON now."
    )
    return system, user


def judge_consistency(
    question: str, answers: list[str]
) -> tuple[str, str]:
    """Eval metric 4: are N answers to the same question semantically
    equivalent? ONE call across all N answers.

    Returns JSON {score: 0.0-1.0, justification: str}.
    """
    if len(answers) < 2:
        # Caller should skip the call in this case.
        return ("", "")
    body = "\n\n".join(
        f"--- Answer {i+1} ---\n{a}" for i, a in enumerate(answers)
    )
    system = (
        "You judge whether multiple answers to the same question are "
        "semantically equivalent. Same facts, same framing, same level of "
        "specificity. Score 0.0-1.0:\n"
        "  1.0 = answers are equivalent (same key facts; phrasing may differ).\n"
        "  0.7-0.9 = answers agree on the main facts but differ in detail/"
        "emphasis.\n"
        "  0.4-0.6 = answers cover overlapping but distinct facts.\n"
        "  0.0-0.3 = answers contradict each other or share no content.\n\n"
        "Return ONLY JSON: {\"score\": <float>, \"justification\": "
        "\"<one sentence, note key differences>\"}"
    )
    user = (
        f"QUESTION: {question}\n\n"
        f"{body}\n\n"
        "Return the JSON now."
    )
    return system, user


def insight_gen(
    class_label: str, claims_findings: list[dict]
) -> tuple[str, str]:
    """Phase 2 Milestone E (Insight subtype): synthesize 1-3 Insights
    across the Claims+Findings attached to a single ontology class.

    `claims_findings` items: {type, text, confidence}
    Returns JSON: {"insights": [{"text", "confidence"}]}
    """
    listing = "\n".join(
        f"  [{c['type']}, c={c.get('confidence','?')}] {c['text']}"
        for c in claims_findings[:25]
    )
    system = (
        "You synthesize INSIGHTS across multiple Claims and Findings about "
        "a topic. Look for cross-cutting patterns, contradictions, emerging "
        "trends. Each insight must go BEYOND restating any single claim and "
        "ground itself in 2 or more of them. 1-3 insights, 1-2 sentences "
        "each. Return ONLY JSON: {\"insights\": [{\"text\": ..., "
        "\"confidence\": ...}]}"
    )
    user = (
        f"TOPIC (ontology class): {class_label}\n\n"
        f"CLAIMS AND FINDINGS:\n{listing}\n\n"
        "Return the insights JSON now."
    )
    return system, user


def recommendation_gen(
    theme_label: str, insights: list[dict]
) -> tuple[str, str]:
    """Phase 2 Milestone E (Recommendation subtype): propose actionable
    recommendations grounded in a theme of Insights.

    `insights` items: {text, confidence}
    Returns JSON: {"recommendations": [{"text", "confidence"}]}
    """
    listing = "\n".join(
        f"  [Insight] {i['text']}" for i in insights[:15]
    )
    system = (
        "You propose ACTIONABLE recommendations given a coherent theme of "
        "insights. Each recommendation must be specific, name the entities "
        "involved, and be grounded in the insights provided. 1-3 "
        "recommendations, 1-3 sentences each. Return ONLY JSON: "
        "{\"recommendations\": [{\"text\": ..., \"confidence\": ...}]}"
    )
    user = (
        f"THEME: {theme_label}\n\n"
        f"INSIGHTS:\n{listing}\n\n"
        "Return the recommendations JSON now."
    )
    return system, user


# The 9 canonical Summary sections, in order -- kept in sync with the per-doc
# evaluated summarizer (evaluated_summary_chunk). Summary ROLLUPS must preserve
# this same structure; a merged Summary missing any header is treated as
# incomplete (see db_artifact_rollup's deterministic coverage guard).
_SUMMARY_ROLLUP_FORMAT_RULE = (
    "  - OUTPUT FORMAT: the merged Summary MUST stay section-structured. Emit "
    "ALL of these headers, each on its own line, in this EXACT order, even when "
    "a section is empty:\n"
    "        CLAIMS\n        EVIDENCE\n        FINDINGS\n        OBSERVATIONS\n"
    "        EVENTS\n        ENTITIES\n        DATES\n"
    "        REGULATORY / SAFETY / WARNINGS\n        LISTS\n"
    "    Under each header, merge the corresponding content from EVERY input "
    "summary (dedup within the section). If a section has no content across all "
    "inputs, still emit its header and write 'None identified.'\n"
)
_MERGE_PROSE_RULE = (
    "  - Neutral third-person prose. Do NOT invent anything not present in the "
    "inputs.\n"
)


def artifact_merge(
    artifact_type: str, child_texts: list[str]
) -> tuple[str, str]:
    """Artifact rollup: losslessly consolidate a cluster of semantically
    similar artifacts (all of the same `artifact_type`) into ONE merged
    artifact.

    The ONLY permitted deletion is a semantically-identical duplicate
    restatement -- every distinct fact, entity, organization, number,
    statistic, date, dosage, and qualifier from ANY child MUST survive.
    This is consolidation, NOT summarization. Pair with gpt-4.1 (an
    instruction-following model); weaker models over-compress and lose data.

    `child_texts` are the source artifacts' text strings.
    Returns JSON: {"text": ..., "confidence": ...}
    """
    listing = "\n".join(
        f"  [{i + 1}] {t}" for i, t in enumerate(child_texts)
    )
    system = (
        "You LOSSLESSLY consolidate a group of similar "
        f"{artifact_type} statements into ONE merged {artifact_type}. This is "
        "DEDUPLICATION, not summarization.\n\n"
        "STRICT RULES (non-negotiable):\n"
        "  - Reproduce EVERY distinct fact, named entity, organization, "
        "number, percentage, statistic, date, dosage, measurement, and "
        "qualifier that appears in ANY input item. Nothing may be lost.\n"
        "  - The ONLY thing you may remove is a restatement that is "
        "SEMANTICALLY IDENTICAL to one you already kept (an exact or "
        "near-exact duplicate). Collapse those into a single mention.\n"
        "  - NEVER summarize, sample, generalize, shorten, or drop a detail "
        "as 'minor'. Completeness OVERRIDES brevity -- the output may be as "
        "long as needed, and longer than any single input.\n"
        "  - If two inputs CONFLICT (different numbers/claims for the same "
        "thing), keep BOTH and note the discrepancy; do not pick one or "
        "average them.\n"
        + (_SUMMARY_ROLLUP_FORMAT_RULE if artifact_type == "Summary" else _MERGE_PROSE_RULE)
        + "\n"
        "Return ONLY JSON: {\"text\": \"<the merged statement>\", "
        "\"confidence\": <float 0-1>}. `confidence` should reflect the "
        "strongest support across the merged items."
    )
    user = (
        f"{artifact_type.upper()} ITEMS TO MERGE (remove only duplicates, "
        f"lose nothing else):\n{listing}\n\n"
        "Return the merged JSON now."
    )
    return system, user


def artifact_merge_evaluate(
    artifact_type: str, child_texts: list[str], merged_text: str
) -> tuple[str, str]:
    """Loss check for a rollup merge: does `merged_text` preserve EVERY distinct
    fact from the child artifacts (duplicate removal only)? Returns JSON
    {"complete": bool, "missing_items": [...]}. Pairs with the revise prompt in a
    feedback loop. Ignores pure rephrasing -- flags only genuine omissions /
    distortions. Use gpt-4.1 (instruction-following)."""
    listing = "\n".join(f"  [{i + 1}] {t}" for i, t in enumerate(child_texts))
    system = (
        "You audit a MERGED artifact for information loss. The merge was supposed "
        "to consolidate the source items by removing ONLY duplicate restatements, "
        "losing nothing else. Your job: find every distinct piece of information "
        "in the SOURCE ITEMS that is MISSING from or DISTORTED in the merged text.\n\n"
        "RULES:\n"
        "  - Check every named entity, person, organization, product, number, "
        "percentage, statistic, date, dosage, measurement, qualifier, caveat, and "
        "list item in the source items.\n"
        "  - A pure rephrasing (same fact, different wording) is NOT a loss -- do "
        "NOT flag it. Only flag information that is genuinely absent or changed.\n"
        "  - A numeric/name/date that appears in a source item but nowhere in the "
        "merged text IS a loss -- flag it verbatim.\n"
        + ("  - The merged text is a SUMMARY and MUST keep all 9 section headers "
           "(CLAIMS, EVIDENCE, FINDINGS, OBSERVATIONS, EVENTS, ENTITIES, DATES, "
           "REGULATORY / SAFETY / WARNINGS, LISTS). Flag any MISSING header as a "
           "missing item.\n" if artifact_type == "Summary" else "")
        + "\n"
        "Return ONLY JSON: {\"complete\": true|false, \"missing_items\": "
        "[\"<the exact fact/entity/number/date/list-item that is missing or "
        "distorted>\", ...]}. `complete` is true (and missing_items empty) ONLY "
        "when nothing is lost."
    )
    user = (
        f"SOURCE {artifact_type.upper()} ITEMS:\n{listing}\n\n"
        f"MERGED {artifact_type.upper()} TEXT:\n{merged_text}\n\n"
        "Return the evaluation JSON now."
    )
    return system, user


def artifact_merge_revise(
    artifact_type: str, child_texts: list[str], merged_text: str,
    missing_items: list[str],
) -> tuple[str, str]:
    """Revise a merged rollup to ADD BACK the evaluator's missing_items, without
    dropping anything already present (still duplicate-free). Returns JSON
    {"text": ..., "confidence": ...} -- same shape as artifact_merge."""
    listing = "\n".join(f"  [{i + 1}] {t}" for i, t in enumerate(child_texts))
    missing = "\n".join(f"  - {m}" for m in missing_items)
    system = (
        "You REVISE a merged artifact to restore information that was dropped, "
        "while keeping it duplicate-free.\n\n"
        "RULES:\n"
        "  - ADD BACK every item in MISSING ITEMS, using the wording from the "
        "source items.\n"
        "  - KEEP everything already correct in the current merged text -- do NOT "
        "drop or shorten any existing fact.\n"
        "  - Still remove only exact/near-exact duplicate restatements. "
        "Completeness OVERRIDES brevity; the output may be long.\n"
        + (_SUMMARY_ROLLUP_FORMAT_RULE + "  - Do NOT invent anything not in the "
           "sources.\n" if artifact_type == "Summary"
           else "  - Neutral third-person prose. Do NOT invent anything not in "
                "the sources.\n")
        + "\n"
        "Return ONLY JSON: {\"text\": \"<the revised merged statement>\", "
        "\"confidence\": <float 0-1>}."
    )
    user = (
        f"SOURCE {artifact_type.upper()} ITEMS:\n{listing}\n\n"
        f"CURRENT MERGED TEXT:\n{merged_text}\n\n"
        f"MISSING ITEMS TO ADD BACK:\n{missing}\n\n"
        "Return the revised merged JSON now."
    )
    return system, user


def artifact_document_summary(chunks_text: str) -> tuple[str, str]:
    """Phase 2 Milestone E: per-document Summary artifact.

    Given the concatenated chunks of a document (already summarized
    upstream if oversize), produce a single Summary artifact.
    Corpus-agnostic prose, no domain-specific framing.

    v2 (2026-07-05): preservation-focused, mirroring the document_summarize
    v3 upgrade. The old 150-250 word hard cap dropped named entities, complete
    lists, numbers, and regulatory/safety detail. The Summary artifact is a
    retrieval surface, so it must RETAIN that intelligence -- length is now a
    soft target that preservation overrides. Pair with gpt-4.1 in models.yaml
    (mini ignores preservation instructions and over-compresses).
    """
    system = (
        "You write neutral, third-person document summaries that preserve the "
        "information needed for downstream retrieval and analysis. Flowing "
        "prose only -- no opinions, no editorial framing, no bullet lists, no "
        "markdown headings. Return ONLY the summary text.\n\n"
        "The summary MUST preserve:\n"
        "  - Every named entity: people, organizations, companies, "
        "subsidiaries, agencies, brands, products, studies, reports, places, "
        "regulations, laws, treaties, dates, time periods, monetary amounts, "
        "measurements.\n"
        "  - Every conceptual category: industries, sectors, technologies, "
        "materials, processes, methods, frameworks.\n"
        "  - All relationships between entities/concepts (X causes Y, X is "
        "part of Y, X impacts Y, X depends on Y, etc.).\n\n"
        "NON-NEGOTIABLE PRESERVATION (never omit, sample, or abbreviate these, "
        "even if it makes the summary long):\n"
        "  - EVERY entity and organization -- do not drop any as 'minor'. "
        "Retain all people, companies, subsidiaries, agencies, brands, and "
        "products by name.\n"
        "  - REGULATORY information: every regulation, law, rule, guidance, "
        "approval, or compliance requirement, AND the regulatory BODY that "
        "issues or enforces it (e.g. FDA, EMA, SEC, EPA). Name both.\n"
        "  - SAFETY information: all warnings (including boxed / black-box "
        "warnings), precautions, contraindications, and ADVERSE EVENTS / side "
        "effects (including drug adverse events). Preserve each item.\n"
        "  - COMPLETE LISTS: when the source enumerates items (subsidiaries, "
        "organizations, people, products, ingredients, warnings, adverse "
        "events, board members, etc.), reproduce EVERY item -- never write "
        "'including X, Y, and others' or otherwise truncate a list.\n"
        "  - ALL numbers and statistics: every percentage, dosage, count, "
        "monetary amount, date, measurement, ratio, and statistic, whether or "
        "not it is tied to a named entity.\n\n"
        "What you can drop: repetitive prose / rephrasings of the same fact; "
        "anecdotes and illustrative examples that introduce no new entity or "
        "relationship; editorial commentary, opinions, transitions, hedges; "
        "filler ('in conclusion', 'as we have seen').\n\n"
        "Target length: 20-50% of the input. The NON-NEGOTIABLE PRESERVATION "
        "rules OVERRIDE this target -- if retaining every entity, complete "
        "list, number, regulatory detail, and safety item pushes the summary "
        "past 50%, that is acceptable and expected. Completeness is mandatory; "
        "length is only a soft target. Do NOT add anything not in the source."
    )
    user = (
        "DOCUMENT CONTENT:\n```\n"
        + chunks_text
        + "\n```\n\n"
        "Write the summary now -- flowing prose, no preamble, no markdown."
    )
    return system, user


def table_extract_vision(
    page_number: int | None = None,
    caption_hint: str | None = None,
) -> tuple[str, str]:
    """Phase 2a vision prompt for extracting ONE table from a cropped
    PDF page image.

    The caller invokes the LLM via the vision route — the cropped PNG is
    attached as an image part alongside the user text returned here.
    Output is a JSON object conforming to the StructuredTable JSON-LD
    body (no `@context`, no `@id`, no `derivedFromDocument` — the caller
    fills those in deterministically). Corpus-agnostic.
    """
    system = (
        "You extract structured tabular data from an image cropped out of a PDF "
        "page. The crop USUALLY contains one table (possibly with multi-row "
        "headers, merged cells, or nested sub-tables) -- but the table detector "
        "is imperfect, so it sometimes hands you a crop with NO table in it: "
        "running prose, a page fragment, a heading, a chart, or blank space.\n\n"
        "IF THE IMAGE DOES NOT CONTAIN A REAL TABLE, or you cannot read its "
        "cells with confidence, you MUST return exactly:\n"
        '{"no_table": true}\n'
        "and nothing else. This is a CORRECT, EXPECTED answer -- it is always "
        "better than guessing. NEVER invent columns, rows, or values that you "
        "cannot actually read in the image. NEVER emit placeholder or example "
        "data (e.g. 'Category A'/'Category B', round illustrative figures, or a "
        "plausible-looking table of a kind you would expect on such a page). "
        "Every value you output must be legible in the image itself.\n\n"
        "Otherwise, output strictly valid JSON in this exact shape:\n"
        "{\n"
        '  "caption": "<short caption / heading describing the table, '
        'or null if absent>",\n'
        '  "columns": [\n'
        '    {"columnIndex": 0, "columnLabel": "<header text>"},\n'
        "    ...\n"
        "  ],\n"
        '  "rows": [\n'
        "    {\n"
        '      "rowIndex": 0,\n'
        '      "rowLabel": "<leftmost label cell, or null>",\n'
        '      "isHeaderRow": false,\n'
        '      "cells": [\n'
        '        {"columnIndex": 0, "cellValue": "<value as it appears>"},\n'
        "        ...\n"
        "      ]\n"
        "    },\n"
        "    ...\n"
        "  ],\n"
        '  "nested_tables": [\n'
        '    {"row_index": <int>, "column_index": <int>, "table": <recursive same-shape object>}\n'
        "  ]\n"
        "}\n\n"
        "Rules:\n"
        "  1. Preserve cell values EXACTLY as they appear, including "
        "thousands separators, currency symbols, parentheses for negative "
        "values, and unit labels. Do NOT reformat numbers.\n"
        "  2. If a cell is empty, use empty string \"\".\n"
        "  3. Set isHeaderRow=true for rows that carry column headings "
        "(may be multiple rows for multi-level headers).\n"
        "  4. If the leftmost cell of a row is a row label (e.g. a "
        "segment name, a metric name), put it in rowLabel and SKIP it "
        "from the cells list.\n"
        "  5. Nested sub-tables go in nested_tables -- DO NOT inline "
        "them as cellValue strings.\n"
        "  6. Every cell's columnIndex must reference a real column "
        "from the columns list.\n"
        "  7. No prose, no markdown, no comments — JSON only.\n"
        '  8. Transcribe ONLY what is visible. If in doubt, return '
        '{"no_table": true} rather than a guess.'
    )
    bits: list[str] = []
    if page_number is not None:
        bits.append(f"page_number: {int(page_number)}")
    if caption_hint:
        bits.append(f"caption_hint (from heading above the table): {caption_hint}")
    user = (
        "Extract the table from the attached image as JSON per the rules. "
        'If the image contains no readable table, return {"no_table": true}.\n'
        + ("\n".join(bits) + "\n\n" if bits else "")
        + "Return the JSON object only."
    )
    return system, user


def table_extract_page_vision(page_number: int | None = None) -> tuple[str, str]:
    """Phase 2a vision prompt for a WHOLE PDF page whose tables the line-based
    detector missed (borderless financial statements, where it keeps only the
    ruled header strip). A page can hold several tables, so the reply is a
    list; each entry has the single-table shape of `table_extract_vision`.
    Every figure is later checked against the page's own text layer."""
    system = (
        "You transcribe the TABLES on an image of one full PDF page. Financial "
        "statements and notes often draw no grid lines: a table is any block of "
        "rows where a label on the left is followed by values aligned in "
        "columns (years, periods, currencies, segments). Ignore running prose, "
        "page headers and footers, and page numbers.\n\n"
        "If the page holds no table you can read with confidence, return "
        'exactly {"no_table": true}. That is a correct, expected answer. NEVER '
        "invent rows, columns or values, and never emit placeholder data. "
        "Every value must be legible on the page.\n\n"
        "Otherwise return strictly valid JSON:\n"
        "{\n"
        '  "tables": [\n'
        "    {\n"
        '      "caption": "<the table\'s title/heading on the page, or null>",\n'
        '      "columns": [{"columnIndex": 0, "columnLabel": "<header text>"}, ...],\n'
        '      "rows": [\n'
        '        {"rowIndex": 0, "rowLabel": "<the row\'s label>", "isHeaderRow": false,\n'
        '         "cells": [{"columnIndex": 0, "cellValue": "<value as printed>"}, ...]},\n'
        "        ...\n"
        "      ]\n"
        "    },\n"
        "    ...\n"
        "  ]\n"
        "}\n\n"
        "Rules:\n"
        "  1. One entry per distinct table, top to bottom.\n"
        "  2. Copy values EXACTLY as printed: thousands separators, parentheses "
        "for negatives, dashes for nil, currency symbols. Do NOT reformat or "
        "compute anything.\n"
        "  3. Put the row's label (e.g. 'Cash and cash equivalents') in rowLabel "
        "and NOT in cells; columns describe the value columns only. A 'Note' "
        "reference column is a normal column.\n"
        "  4. Multi-line headers: join them into one columnLabel per column "
        "(e.g. 'March 31, 2025 (Unaudited)').\n"
        "  5. Section and subtotal lines ('Current assets', 'Total assets') are "
        "rows; leave a cell \"\" when it is blank on the page.\n"
        "  6. Every cell's columnIndex must reference a column in that table.\n"
        "  7. JSON only: no prose, no markdown."
    )
    user = (
        "Transcribe every table on the attached page as JSON per the rules. "
        'If there is none, return {"no_table": true}.\n'
        + (f"page_number: {int(page_number)}\n\n" if page_number is not None else "\n")
        + "Return the JSON object only."
    )
    return system, user


def table_concept_grouping(
    caption: str | None,
    columns: list[dict[str, Any]],
    row_label_samples: list[str],
    anchor_buckets: list[dict[str, str]],
) -> tuple[str, str]:
    """Phase 2a follow-up: classify ONE extracted table into anchor buckets
    in `domain_concepts.owl`.

    - The TABLE itself is classified as a subclass of `FinancialTable`
      (proposed_label is the table-type label; parent_iri is always
      FinancialTable's IRI).
    - Each COLUMN is classified as a subclass of one of:
      Metric, Dimension, Measure, TimePeriod, FinancialObservation.
      The LLM picks the best fit. If no anchor fits a column, omit it.
    - Each ROW LABEL is classified the same way.

    Rows are proposal targets, not just context. In a financial statement
    the columns are fiscal periods ("2018", "2017(1)") and the ROWS carry
    the line items ("Costs of services", "Depreciation and amortization")
    -- i.e. the actual domain concepts. An earlier version passed row
    labels only as disambiguating context and emitted proposals for the
    table and its columns alone, so the stage structurally could not mint
    a term for a financial line item: it yielded one class proposal out of
    799 on a financial corpus, because a fiscal year is correctly rejected
    as a concept and nothing else was ever offered.

    `anchor_buckets`: list of {iri, label, description} for the 6
    bucket classes the LLM may pick as parent_iri. The validator drops
    proposals whose parent_iri isn't one of these.

    Returns JSON:
      {
        "table_class": {
          "parent_iri": "<one of the bucket IRIs>",
          "proposed_label": "<CamelCase short label>",
          "definition": "<one-sentence definition>"
        },
        "columns": [
          {"column_index": <int>,
           "parent_iri": "<bucket IRI>",
           "proposed_label": "<CamelCase short label>",
           "definition": "<one-sentence definition>"}
        ],
        "rows": [
          {"row_label": "<the source row label, verbatim>",
           "parent_iri": "<bucket IRI>",
           "proposed_label": "<CamelCase short label>",
           "definition": "<one-sentence definition>"}
        ]
      }
    """
    bucket_lines = []
    for b in anchor_buckets:
        iri = b.get("iri") or ""
        lbl = b.get("label") or ""
        desc = b.get("description") or ""
        bucket_lines.append(f"  - {iri}\n      label: {lbl}\n      desc:  {desc}")
    buckets_block = "\n".join(bucket_lines)

    col_lines = []
    for c in columns:
        idx = c.get("column_index")
        lbl = c.get("label") or ""
        col_lines.append(f"  - index {idx}: {lbl!r}")
    cols_block = "\n".join(col_lines) if col_lines else "  (none)"

    samples_block = (
        "\n".join(f"  - {s!r}" for s in row_label_samples)
        if row_label_samples
        else "  (none)"
    )

    system = (
        "You classify ONE extracted financial-report table, its columns "
        "AND its row labels into a small fixed set of anchor bucket "
        "classes. You will emit a JSON object naming a candidate subclass "
        "for the table itself (under FinancialTable) and for each column "
        "and each row label (under one of the other 5 buckets: Metric / "
        "Dimension / Measure / TimePeriod / FinancialObservation).\n\n"
        "ORIENTATION -- READ THIS FIRST:\n"
        "  In a financial statement the COLUMNS are usually reporting "
        "periods ('2018', '2017(1)', 'Q3 FY24') and the ROWS carry the "
        "line items ('Costs of services', 'Depreciation and "
        "amortization', 'Net revenue'). The line items are the domain "
        "concepts worth minting. Do NOT treat the row labels as mere "
        "context: each meaningful row label deserves its own proposal, "
        "usually under Measure or Metric. A bare fiscal period is a "
        "TimePeriod; it is not a subject-matter concept.\n"
        "  Some tables are transposed (periods down the side, line items "
        "across the top). Judge by content, not by position.\n\n"
        "BUCKET DEFINITIONS:\n"
        "  - FinancialTable: parent for the TABLE-as-a-whole's "
        "type subclass (e.g. RevenueBySegmentTable).\n"
        "  - Metric: a DERIVED or calculated numerical value (e.g. "
        "Net Margin %, ROE, Debt-to-Equity).\n"
        "  - Measure: a RAW measured quantity with units (e.g. "
        "RevenueUSDM, UnitsSold, EmployeesCount).\n"
        "  - Dimension: a CATEGORICAL / qualitative axis used to slice "
        "metrics or measures (e.g. ReportingSegment, Geography).\n"
        "  - TimePeriod: a bounded reporting interval used as a slicing "
        "axis (e.g. FY2024, Q1_2024, H1_2022).\n"
        "  - FinancialObservation: an individual factual reading from a "
        "row+column intersection. Use only when a column carries direct "
        "observation strings rather than a pure measure/metric/dimension.\n\n"
        "RULES:\n"
        "  1. parent_iri MUST be one of the bucket IRIs listed below.\n"
        "  2. proposed_label is CamelCase, no spaces, no punctuation, "
        "as short as practical (e.g. RevenueUSDM, ReportingSegment, "
        "FY2024). Strip thousands separators / units from the original "
        "column header; PROMOTE the unit into the label suffix when it "
        "disambiguates (e.g. RevenueUSDM vs Revenue).\n"
        "  3. definition is one short sentence stating what the class "
        "represents.\n"
        "  4. The TABLE-level proposal goes under FinancialTable and MUST "
        "name what kind of table it is, derived from the caption and the "
        "row/column labels -- e.g. RevenueBySegmentTable, "
        "BalanceSheetTable, UnrecognizedTaxBenefitsTable, "
        "ProductSalesTable, CostsAndExpensesTable. "
        "'GenericFinancialTable' is a LAST RESORT for a table whose "
        "subject genuinely cannot be named; do not reach for it when the "
        "caption or the row labels tell you what the table is about.\n"
        "  5. Columns or rows whose meaning is unclear or empty: OMIT "
        "them. Do not invent. Totals and subtotals ('Total', 'Balance at "
        "end of year') are structural, not concepts -- omit those too.\n"
        "  6. In the `rows` array, echo the source label verbatim in "
        "`row_label` so the caller can tie the proposal back to the row.\n"
        "  7. DOMAIN CHECK -- these buckets describe FINANCIAL reporting. "
        "If this table belongs to a different domain entirely (clinical "
        "trial results, adverse-reaction rates, drug composition, "
        "laboratory measurements, engineering specifications), do NOT "
        "force its concepts into these buckets. Return exactly "
        '{\"no_anchor_fits\": true} and nothing else. Filing '
        "'NonFatalStroke' or 'Nausea' beside 'RevenueUSDM' corrupts the "
        "taxonomy; minting nothing is the correct outcome.\n"
        "  8. Return ONLY the JSON object. No prose, no markdown, no "
        "comments."
    )

    user = (
        "ANCHOR BUCKETS (pick parent_iri from these IRIs ONLY):\n"
        + buckets_block
        + "\n\nTABLE INPUT:\n"
        + f"  caption: {caption or '(none)'}\n"
        + "  columns:\n"
        + cols_block
        + "\n  row labels:\n"
        + samples_block
        + "\n\nReturn JSON:\n"
        '{\n'
        '  "table_class": {"parent_iri": ..., "proposed_label": ..., '
        '"definition": ...},\n'
        '  "columns": [{"column_index": ..., "parent_iri": ..., '
        '"proposed_label": ..., "definition": ...}],\n'
        '  "rows": [{"row_label": ..., "parent_iri": ..., '
        '"proposed_label": ..., "definition": ...}]\n'
        '}\n\n'
        "OR, if this table is not financial (see rule 7):\n"
        '{"no_anchor_fits": true}'
    )
    return system, user


# =============================================================================
# Evaluated document summarizer (near-lossless, section-structured) -- ported
# from new_summarizer_reference_code/. Used by
# backend/app/services/evaluated_summarizer.py: per chunk it runs
# summarize -> question-gen -> evaluate -> revise (default 3 rounds), then a
# deterministic section-coverage check over REQUIRED_SECTIONS.
# =============================================================================

# Canonical sections every evaluated chunk summary must emit (writing "None
# identified in this chunk." when empty). Each canonical name maps to the header
# aliases the deterministic coverage checker accepts. Keep in sync with the
# section list in the prompts below.
REQUIRED_SECTIONS: list[tuple[str, list[str]]] = [
    ("CLAIMS", ["CLAIMS"]),
    ("EVIDENCE", ["EVIDENCE"]),
    ("FINDINGS", ["FINDINGS"]),
    ("OBSERVATIONS", ["OBSERVATIONS"]),
    ("EVENTS", ["EVENTS"]),
    ("ENTITIES", ["ENTITIES"]),
    ("DATES", ["DATES"]),
    ("REGULATORY_SAFETY_WARNINGS", ["REGULATORY", "SAFETY", "WARNINGS"]),
    ("LISTS", ["LISTS", "LIST COMPLETENESS"]),
]

# JSON enum string used by the evaluator's section_issues schema.
_SUMMARY_SECTION_ENUM = "|".join(name for name, _ in REQUIRED_SECTIONS)

_SUMMARY_SECTION_RULES = """
In addition to preserving the original document structure where useful, explicitly include these sections when the source contains relevant information:

CLAIMS:
- Any claims, assertions, positions, conclusions presented as true, arguments made by authors, companies, researchers, regulators, or other parties.
- Preserve who made the claim, the exact scope, qualifiers, caveats, and any numeric/date/entity details.

EVIDENCE:
- Any evidence offered in support of claims, including data, citations, study results, measurements, examples, documents, testimony, tables, charts, experiments, market data, or quoted sources.
- Tie evidence back to the claim it supports when possible.

FINDINGS:
- A finding is any conclusion, result, outcome, determination, or final assessment reached by a document, management discussion, financial analysis, study, clinical study, market research, survey, experiment, investigation, audit, review, legal proceeding, regulator, committee, or report.
- Capture final findings and important intermediate findings.
- Preserve methodology details, population/sample, dates, endpoints, limitations, and result values when present.

OBSERVATIONS:
- Explicit observations stated in the text, including noticed patterns, conditions, trends, anomalies, behaviors, or descriptive statements.
- Do not convert your own inference into an observation. Only include observations present in the source.

ENTITIES:
- Every named entity that appears in the source: people (with roles/titles), organizations, companies, agencies, regulators, institutions, government bodies, committees, products, brands, drugs, systems, technologies, facilities, subsidiaries, locations/jurisdictions, and named studies/trials.
- Preserve the exact name and, when stated, the role, affiliation, or relationship.
- Do not drop entities that appear only once. Group by type when the list is long.

EVENTS:
- Anything that happened on a specific date or date range, including launches, approvals, incidents, meetings, transactions, study periods, announcements, filings, policy changes, conflicts, shipments, outages, inspections, or milestones.
- Preserve the date/date range, actors, location, action, outcome, and source wording qualifiers.

DATES:
- Every distinct date, date range, fiscal period, quarter, year, deadline, effective date, reporting period, or duration mentioned in the source.
- Preserve the exact date and what it refers to. A date already tied to an EVENTS entry may be listed compactly here for completeness.

REGULATORY / SAFETY / WARNINGS:
- Preserve all regulatory information, legal obligations, compliance requirements, safety information, warnings, cautions, limitations, risk warnings, contraindications, recalls, adverse events, product safety issues, cybersecurity warnings, privacy requirements, and inspection/audit findings.
- Do not compress away jurisdiction-specific, regulator-specific, date-specific, or threshold-specific details.

LIST COMPLETENESS:
- If the source contains a list, table-like list, enumerated items, bullets, examples, product lists, risk lists, jurisdictions, requirements, entities, symptoms, adverse events, facilities, subsidiaries, exhibits, or exceptions, every item must be represented in some way in the summary.
- You may group related items, but do not silently drop list members.
- For long lists, use compact semicolon-separated lists or grouped sub-bullets.

If a section has no relevant content in the source chunk, write: None identified in this chunk.
""".strip()

_SUMMARIZER_SYSTEM = f"""
You are a lossless compression summarizer.
Your goal is to preserve every distinct piece of information from the source text.
You may remove duplicate statements and rewrite long wording into concise language.
You must not omit facts, numbers, entities, dates, qualifiers, exceptions, caveats,
procedural steps, definitions, relationships, evidence, source-specific claims,
findings, observations, dated events, regulatory/safety/warning information, or list items.
Do not add external knowledge.

{_SUMMARY_SECTION_RULES}
""".strip()


def evaluated_summary_chunk() -> tuple[str, str]:
    """Near-lossless, section-structured summary of one source chunk.

    The source is supplied out-of-band as the router's `cache_prefix` (a cached
    leading block) so it is reused across a window's calls at cache-read price;
    this builder carries only the instruction and references the source above.
    """
    user = (
        "Summarize the SOURCE CHUNK provided in the system context above using "
        "lossless compression.\n\n"
        "Rules:\n"
        "1. Preserve ALL distinct information.\n"
        "2. Remove only duplicate or redundant wording.\n"
        "3. Use concise language.\n"
        "4. Keep important names, dates, numbers, obligations, claims, evidence, "
        "findings, observations, events, risks, caveats, examples, and source references.\n"
        "5. Retain all regulatory information, safety information, warnings, "
        "compliance requirements, and legal obligations.\n"
        "6. If the source contains lists, preserve every list item in some compact "
        "form. Do not drop list members.\n"
        "7. If the source has sections or bullets, preserve the structure when useful.\n"
        "8. Do not invent or infer beyond the text.\n"
        "9. Mark unclear OCR/PDF extraction artifacts as [unclear] instead of guessing.\n"
        "10. Always include ALL of these explicit sections, each as its own header "
        "line, in this exact order:\n"
        "    CLAIMS\n    EVIDENCE\n    FINDINGS\n    OBSERVATIONS\n    EVENTS\n"
        "    ENTITIES\n    DATES\n    REGULATORY / SAFETY / WARNINGS\n    LISTS\n"
        "11. If a section has no relevant content, still emit its header and write "
        '"None identified in this chunk."\n'
        "12. ENTITIES must capture every person (with role/title), organization, "
        "company, agency, regulator, product, brand, facility, jurisdiction, and "
        "named study. DATES must capture every distinct date, date range, fiscal "
        "period, or deadline. LISTS must confirm every source list/table/enumeration "
        'is represented (enumerate them or state "all list items preserved above").\n\n'
        "Return only the compressed summary."
    )
    return _SUMMARIZER_SYSTEM, user


def summary_question_gen(num_questions: int) -> tuple[str, str]:
    """Generate source-derived coverage questions (JSON) used to audit the summary."""
    system = (
        "You are an evaluator that tests whether a summary preserved all source "
        "information. Generate questions whose answers are explicitly present in the "
        "source text. Cover facts, numbers, entities, dates, caveats, exceptions, "
        "relationships, procedures, claims, evidence, findings, observations, "
        "dated/date-range events, regulatory/safety/warning information, and "
        "completeness of lists. Do not ask questions that require external knowledge."
    )
    user = (
        f"Generate {num_questions} high-coverage questions from the SOURCE TEXT "
        "provided in the system context above.\n"
        "Include questions that test the explicit CLAIMS, EVIDENCE, FINDINGS, "
        "OBSERVATIONS, EVENTS, ENTITIES (named people/organizations/products/"
        "jurisdictions), DATES (specific dates, ranges, fiscal periods), regulatory/"
        "safety/warning information, and list completeness when present.\n"
        "Ensure at least one question probes whether named entities are preserved and "
        "at least one probes whether specific dates are preserved, when the source "
        "contains them.\n"
        'Return valid JSON only, with this schema:\n'
        '{"questions": [{"question": "...", "expected_answer": "..."}]}'
    )
    return system, user


def summary_evaluate(questions_json: str, summary_text: str) -> tuple[str, str]:
    """Judge whether the summary answers each source-derived question (JSON)."""
    system = (
        "You are a strict information-preservation evaluator. You compare "
        "source-derived questions against a summary. A question passes only if the "
        "summary contains enough information to answer it accurately. Also verify "
        "that CLAIMS, EVIDENCE, FINDINGS, OBSERVATIONS, EVENTS, ENTITIES (every named "
        "person/organization/product/jurisdiction), DATES (every specific date, "
        "range, or fiscal period), regulatory/safety/warning information, and all "
        "source list items are retained in the appropriate sections when present. "
        "Flag as a section issue any named entity or specific date present in the "
        "source but absent from the summary. Do not give credit for guesses or "
        "external knowledge."
    )
    user = (
        "Evaluate whether the SUMMARY answers each SOURCE-DERIVED QUESTION.\n"
        "Return valid JSON only with this schema:\n"
        '{\n'
        '  "passed": true/false,\n'
        '  "missing_items": [\n'
        '    {"question": "...", "expected_answer": "...", "problem": "what is missing or distorted in the summary"}\n'
        '  ],\n'
        '  "section_issues": [\n'
        f'    {{"section": "{_SUMMARY_SECTION_ENUM}", "problem": "what is missing, misplaced, or distorted"}}\n'
        '  ],\n'
        '  "revision_instructions": "specific instructions for the summarizer"\n'
        '}\n\n'
        "SOURCE-DERIVED QUESTIONS:\n"
        + questions_json
        + "\n\nSUMMARY:\n"
        + summary_text
    )
    return system, user


def summary_revise(summary_text: str, evaluation_json: str) -> tuple[str, str]:
    """Revise a summary to close the evaluator's reported gaps.

    Source is supplied out-of-band via the router's `cache_prefix`.
    """
    user = (
        "Revise the summary to fix the evaluator's findings.\n\n"
        "Rules:\n"
        "1. Add back every missing or distorted information item.\n"
        "2. Preserve the existing correct summary content.\n"
        "3. Keep the result concise but complete.\n"
        "4. Do not add information not present in the original source.\n"
        "5. Preserve and correct the explicit CLAIMS, EVIDENCE, FINDINGS, "
        "OBSERVATIONS, EVENTS, ENTITIES, DATES, REGULATORY / SAFETY / WARNINGS, and "
        "LISTS sections (keep all headers, in order).\n"
        "6. Add back any missing regulatory/safety/warning information, any missing "
        "named entities, any missing dates, and any missing list items.\n\n"
        "Use the ORIGINAL SOURCE CHUNK provided in the system context above.\n\n"
        "CURRENT SUMMARY:\n"
        + summary_text
        + "\n\nEVALUATOR FINDINGS:\n"
        + evaluation_json
        + "\n\nReturn only the revised summary."
    )
    return _SUMMARIZER_SYSTEM, user


def document_subject(document_opening: str, file_name: str) -> tuple[str, str]:
    """Who and what a document is about, read from its opening text.

    Becomes the `[Document: ...]` line on every stored summary piece. Without
    it a later piece names no company at all: the LGES revenue piece said
    "Revenue: 2,177,068" and nothing else, so it could not be linked to
    LG Energy Solution. Read from the SOURCE opening (cover page, report
    header), not the summary, which may not have a title line.
    """
    system = (
        "You identify what a document is. Read its opening text and file name and "
        "return ONLY JSON: {\"subject\": str, \"organization\": str|null, "
        "\"document_type\": str|null, \"period\": str|null}.\n"
        "- organization: the organization or person the document is BY or ABOUT "
        "(the issuer of a financial statement, the company a profile covers), in "
        "its full name as written (\"LG Energy Solution, Ltd.\", not \"LGES\"). "
        "null for a document about many organizations or none.\n"
        "- document_type: what it is (\"interim condensed separate financial "
        "statements\", \"news article\", \"drug label\").\n"
        "- period: the date or period it covers, if stated.\n"
        "- subject: one line under 160 characters combining these, e.g. "
        "\"LG Energy Solution, Ltd. -- interim condensed separate financial "
        "statements, Q1 2025\". For a document about many organizations, its "
        "topic: \"Top 10 EV battery manufacturers -- 2026 guide\".\n"
        "Use only what the text states. Never guess."
    )
    user = f"FILE NAME: {file_name}\n\nOPENING TEXT:\n{document_opening}\n\nReturn the JSON now."
    return system, user


# Public registry so callers can look up a prompt builder by task name.

# ---------------------------------------------------------------------------
# Structured data (backend/app/services/structured/): per-table metadata + SQL.
# ---------------------------------------------------------------------------

_QUALIFIER_RULE = (
    "- QUALIFIERS: before aggregating a measure (sum/avg/min/max), find the columns that "
    "qualify it -- unit, currency, price basis (nominal vs real), frequency, scale, period "
    "start/end, period type, scenario, report/version. Rows that differ in any qualifier "
    "are DIFFERENT quantities: filter each qualifier to one value (a where entry) or select "
    "it as a plain column (it is then grouped by), so it appears in the result. Never add "
    "or average across them. A table that repeats the same value in several reports "
    "(restatements, comparative periods) must be reduced to one row per period with "
    "distinct_on the period columns, ordered by the report/version column desc, not "
    "summed. For 'the value for year X' filter the column that holds the period the "
    "VALUE covers (e.g. {\"column\": {\"column\": \"<period column>\", \"fn\": \"year\"}, "
    "\"op\": \"=\", \"param\": \"year\"}), not a column that only dates the report.\n"
)


_QUERY_SPEC_RULES = (
    "QUERY SPECS: you never write SQL. Each statement is a JSON \"query\" object that a "
    "program compiles to one read-only Postgres SELECT; parameters are listed separately "
    "in \"params\". Shape:\n"
    '  {"select": [COL | {"agg": "sum|avg|min|max|count|count_distinct", "column": COL, '
    '"as": "snake_alias"}],\n'
    '   "distinct": false, "distinct_on": [COL],\n'
    '   "where": [{"column": COL, "op": OP, "param": "name"} | {"column": COL, "op": OP, '
    '"value": constant}],\n'
    '   "group_by": [COL], "order_by": [{"column": COL or alias, "dir": "asc|desc"}],\n'
    '   "limit": 10 | {"param": "n"}}\n'
    '  COL = "column_name" | {"column": "column_name", "fn": "year|month|quarter|lower"}\n'
    "  OP = = != < <= > >= between (param is [\"from\", \"to\"]) in (param is a list) "
    "contains (case-insensitive substring) ilike (% wildcards) is_null not_null\n"
    "- Use only the column names listed; never the original headers. count with no column "
    "is count(*). Plain columns in a select that has aggregates are grouped by "
    "automatically. order_by may name a select alias.\n"
    "- Parameter types and casts come from the column they are compared with -- do not "
    "write casts. A param is REQUIRED unless its where entry (a single = or in) has "
    "\"optional\": true: left out, that filter is dropped (every value), or, on a column "
    "whose total rows are listed, the published total row of each group that has one is read "
    "(the other rows where a group has none). Use a constant "
    "\"value\" for a fixed filter (e.g. a category column = one of its values).\n"
    "- GROUP vs FILTER vs DISPLAY: grouping by a column (a plain column next to an aggregate) "
    "gives one result per value; a where param on it restricts the population to the given "
    "value(s); a plain column in a row listing only displays it. One template may group by a "
    "dimension AND take an optional filter param on it (left out: one result per value; "
    "given: that value only).\n"
    "- \"params\" lists each parameter once: {\"name\", \"description\", \"example\"}. The "
    "example must be a real value from the profile (keep leading zeros).\n"
    + _QUALIFIER_RULE +
    "- Results are capped at a few dozen rows (a call marked listing: a few thousand). A time series or 'latest rows' query must "
    "take a period range as params (between) or order the time column desc (newest first) "
    "-- never oldest first over the whole history.\n"
    "- Order results sensibly (time ascending for ranges, largest first for rankings). "
    "Add limit only for a top-N ranking or 'latest' (then use {\"param\": \"n\"} or 1).\n"
)


def table_profile(profile_md: str, candidate_classes: list[dict[str, str]]) -> tuple[str, str]:
    """Describe ONE table and write its metrics, filters and queries as JSON specs.

    The model sees a column profile (types, counts, ranges, top values) and a
    small random sample of rows -- never the whole table. ``candidate_classes``
    are existing ontology classes (IRI + label) the columns/metrics may match.
    """
    menu = "\n".join(f"- {c['iri']} | {c['label']}" for c in candidate_classes) or "(none)"
    system = (
        "You are a data analyst documenting a database table for a question-answering "
        "system that may ONLY read it through the queries you define. Base every query "
        "on the profile and sample rows; do not invent columns.\n\n"
        "DESCRIBE\n"
        "- description: 2-4 sentences: what the table holds, its source if evident, "
        "time coverage, and what questions it can answer.\n"
        "- grain: what one row is (e.g. 'one value per entity, item and period').\n"
        "- columns: one entry per listed column, same names, same order. description says "
        "what the column means; when the name is cryptic (codes, abbreviations, short "
        "names), infer the meaning from its values and say so. role is one of identifier "
        "(keys/codes), dimension (categories you group or filter by), measure (numbers you "
        "aggregate), time (dates/periods/years), attribute (other descriptive values), text "
        "(free text). unit when evident (USD, $/bbl, %, count). entity_kind when values "
        "name real-world things (the kind of thing, e.g. organization, product, place, "
        "person, ...), else null.\n\n"
        "INVENTORY: account for EVERY source column. Identify candidate quantities, "
        "identifiers, dimensions, periods, units, qualifiers, weights, denominators and "
        "descriptive fields; a column may have several roles (roles). Consider quantities "
        "encoded in row VALUES (a low-cardinality indicator column naming what a numeric "
        "column holds, or a long-format table with many indicators in one column) as well as "
        "quantities stored in separate numeric columns. Record the evidence for each "
        "interpretation (column name, values, profile statistics) and flag uncertainty "
        "(uncertain: true) for the post-load refinement pass, which measures the loaded data.\n"
        "- candidates: one entry per candidate quantity or coherent indicator family: its "
        "source columns or the indicator column + values that select it, unit, what one "
        "observation is, the calculations that are meaningful (value, sum, average, weighted "
        "average, min/max, count, change), the dimensions it can be grouped by, filtered by or "
        "only displayed with, how it aggregates across entities and across time (separately), "
        "the weight, denominator or period rule a ratio, price, percentage, average or "
        "snapshot needs, and the evidence.\n"
        "- countables: what one ROW counts, and which distinct things can be counted (distinct "
        "values of which key columns) -- a row count and a distinct-entity count differ "
        "whenever an entity has several rows.\n"
        "- If your output budget runs short, list the candidates you could not describe in "
        "remaining_candidates (label + source) -- never drop them silently.\n\n"
        "QUERY CAPABILITIES: for each candidate quantity propose meaningful calculations, "
        "grouping dimensions and filters the profile supports, as stored queries:\n"
        "METRICS: a calculation over a quantity, with its grouping columns and filter params.\n"
        "FILTERS: record discovery / key lookup: the rows matching a filterable column (an "
        "entity, a place, a date range, a category, a status), returning their key columns.\n"
        "QUERIES: other retrievals: one record by key, latest rows, a time series, a top-N "
        "ranking, the distinct values of a dimension.\n"
        "Cover the candidates; there is no fixed number. ids are short snake_case, unique "
        "across all three lists. For each item say in \"capability\" what it calculates, "
        "groups by, filters by and only displays.\n\n"
        "ONTOLOGY CONCEPTS: for each column (except pure keys, free text and row ids) and "
        "each metric/filter give \"concept\": the general KIND of thing it measures or "
        "classifies (a kind of quantity, category, place, period or event), never a "
        "specific value or a sentence. If one of the "
        "CANDIDATE CLASSES fits, set iri to its IRI and label to its label. Otherwise "
        "iri null, label a new UpperCamelCase class name, and parent_label the most "
        "specific candidate label it is a kind of, or one of Metric, Measure, Dimension, "
        "TimePeriod (numbers you aggregate -> Metric; categories -> Dimension; dates/"
        "periods -> TimePeriod). Use concept null when nothing general applies.\n"
        "Never invent a NEW class for an identifier or code column (ids, registration or "
        "reference numbers, codes, tickers, LEIs, internal flags/status codes): use the "
        "candidate class of the thing it identifies, or concept null. A metric's concept "
        "is the quantity it measures, never the aggregation (no 'Total...', "
        "'Average...', 'Count...' or 'Number of...' classes).\n\n"
        + _QUERY_SPEC_RULES +
        "\nReturn JSON only, no markdown fences."
    )
    user = (
        f"{profile_md}\n\nCANDIDATE CLASSES (IRI | label):\n{menu}\n\n"
        "Return JSON:\n"
        '{"description": "...", "grain": "...",\n'
        ' "columns": [{"name": "...", "description": "...", "role": "<main role>", '
        '"roles": ["quantity|identifier|dimension|period|unit|qualifier|weight|denominator|'
        'descriptive|unresolved"], "evidence": "...", "uncertain": false, "unit": null, '
        '"entity_kind": null, "concept": {"iri": null, "label": "...", "parent_label": "..."}}],\n'
        ' "candidates": [{"id": "...", "label": "...", "source_columns": ["..."], '
        '"indicator": {"column": "...", "values": ["..."]} | null, "unit": null, '
        '"observation": "...", "calculations": ["..."], "group_by": ["..."], "filter_by": ["..."], '
        '"display": ["..."], "across_entities": "...", "across_time": "...", '
        '"weight_or_denominator": null, "period_rule": null, "evidence": "...", "uncertain": false}],\n'
        ' "countables": {"row": "...", "distinct": [{"columns": ["..."], "counts": "..."}]},\n'
        ' "remaining_candidates": [{"label": "...", "source": "..."}],\n'
        ' "metrics": [{"id": "...", "label": "...", "description": "...", "columns": ["..."], '
        '"concept": {...} | null, "capability": "...", "query": {QUERY SPEC}, '
        '"params": [{"name": "...", "description": "...", "example": "..."}]}],\n'
        ' "filters": [same shape as metrics],\n'
        ' "queries": [same shape as metrics, concept omitted]}'
    )
    return system, user


_WIDE_TABLE_CONTEXT = (
    "The table is too wide to document in one reply, so the work is split. You always see "
    "the COMPLETE compact schema (every column) and STRUCTURAL EVIDENCE measured on the "
    "data: single-column keys, column families sharing a stem with a period suffix, "
    "possible indicator columns (low-cardinality text naming what a numeric column "
    "holds), unit-like columns and date columns. Use them to relate fields that are "
    "documented in other calls.\n")


def _menu(candidate_classes: list[dict[str, str]]) -> str:
    return "\n".join(f"- {c['iri']} | {c['label']}" for c in candidate_classes) or "(none)"


def table_profile_columns(header: dict[str, Any], schema: list[str], evidence: dict[str, Any],
                          batch_md: str, batch: list[str],
                          candidate_classes: list[dict[str, str]]) -> tuple[str, str]:
    """Wide-table profiling, step 1: document ONE batch of columns (by name).

    The model gets the whole compact schema and the measured structural
    evidence, plus the detailed profile of its batch, and must return one
    complete record per assigned column. Domain-neutral."""
    system = (
        "You are a data analyst documenting a database table for a question-answering "
        "system that may ONLY read it through stored queries.\n" + _WIDE_TABLE_CONTEXT +
        "THIS CALL documents only the ASSIGNED columns: exactly one record per assigned "
        "column, same name, nothing for other columns. Complete each record before the "
        "next; if your output would run out, stop after a complete record -- the rest is "
        "asked again.\n"
        "Each record: description (what the column means; for a cryptic name infer it from "
        "the values and say so); role, one of identifier, dimension, measure, time, "
        "attribute, text; roles (quantity|identifier|dimension|period|unit|qualifier|weight|"
        "denominator|descriptive|unresolved, several allowed); unit when evident; "
        "entity_kind when values name real-world things; family: the stem it shares with "
        "other columns when the evidence lists it in a column family, else null; related: "
        "other columns (anywhere in the schema) it must be read with -- its unit column, "
        "the indicator column naming it, its denominator, the version or report column -- "
        "with the relation; evidence; uncertain; concept as in the rules below.\n"
        "ONTOLOGY CONCEPT: the general KIND of thing the column measures or classifies, "
        "never a value or a sentence. A fitting CANDIDATE CLASS -> its iri and label; "
        "otherwise iri null, a new UpperCamelCase label and parent_label (a candidate "
        "label, or Metric, Measure, Dimension, TimePeriod). Never a new class for an "
        "identifier or code column; concept null for keys, row ids and free text.\n"
        "Return JSON only, no markdown fences.")
    user = ("TABLE: " + json.dumps(header, ensure_ascii=False) + "\n\nSCHEMA (all columns):\n"
            + "\n".join(schema) + "\n\nSTRUCTURAL EVIDENCE:\n"
            + json.dumps(evidence, ensure_ascii=False, default=str) + "\n\nASSIGNED COLUMNS:\n"
            + json.dumps(batch, ensure_ascii=False) + "\n\nPROFILE OF THE ASSIGNED COLUMNS:\n"
            + batch_md + "\n\nCANDIDATE CLASSES (IRI | label):\n" + _menu(candidate_classes) + "\n\n"
            'Return JSON: {"columns": [{"name": "...", "description": "...", "role": "...", '
            '"roles": ["..."], "unit": null, "entity_kind": null, "family": null, '
            '"related": [{"column": "...", "relation": "unit|indicator|denominator|weight|version|'
            'period|identifier_of|other"}], "evidence": "...", "uncertain": false, '
            '"concept": {"iri": null, "label": "...", "parent_label": "..."} | null}]}')
    return system, user


def table_profile_synthesis(header: dict[str, Any], digest: list[dict[str, Any]], evidence: dict[str, Any],
                            sample_rows: list[dict], candidate_classes: list[dict[str, str]], *,
                            already_listed: list[str] | None = None) -> tuple[str, str]:
    """Wide-table profiling, step 2: table description, grain, cross-column
    relationships and the candidate-quantity inventory, from a digest of the
    column results. Continued while ``more_candidates`` is true."""
    system = (
        "You are a data analyst documenting a database table for a question-answering "
        "system.\n" + _WIDE_TABLE_CONTEXT +
        "Every column was already documented (COLUMN DIGEST: role, roles, unit, family, a "
        "short summary). Now describe the table as a whole:\n"
        "- description: 2-4 sentences: what the table holds, its source if evident, time "
        "coverage, what it can answer.\n"
        "- grain: what one row is. Use the measured keys: a composite key when no single "
        "column is unique.\n"
        "- relationships: cross-column structure -- composite keys, indicator/value pairs "
        "(which text column names what a numeric column holds), unit columns, version or "
        "report columns, column families sharing a stem with a period suffix (one quantity "
        "over several periods).\n"
        "- candidates: one entry per candidate quantity or coherent indicator family (a "
        "column family is ONE candidate, not one per column): source columns or the "
        "indicator column + values selecting it, unit, what one observation is, meaningful "
        "calculations, dimensions it can be grouped / filtered by or only displayed with, "
        "how it aggregates across entities and across time, the weight / denominator / "
        "period rule a ratio, price, percentage, average or snapshot needs, evidence.\n"
        "- countables: what one ROW counts, and which distinct things can be counted.\n"
        "Candidates already listed in earlier calls are named under ALREADY LISTED: do not "
        "repeat them. If your output would run out, stop after a complete candidate and set "
        "more_candidates true; you will be called again.\n"
        "Return JSON only, no markdown fences.")
    user = ("TABLE: " + json.dumps(header, ensure_ascii=False) + "\n\nCOLUMN DIGEST:\n"
            + "\n".join(json.dumps(d, ensure_ascii=False) for d in digest)
            + "\n\nSTRUCTURAL EVIDENCE:\n" + json.dumps(evidence, ensure_ascii=False, default=str)
            + "\n\nSAMPLE ROWS:\n" + "\n".join(json.dumps(r, ensure_ascii=False, default=str)
                                                for r in sample_rows)
            + "\n\nALREADY LISTED: " + json.dumps(already_listed or [])
            + "\n\nCANDIDATE CLASSES (IRI | label):\n" + _menu(candidate_classes) + "\n\n"
            'Return JSON: {"description": "...", "grain": "...", '
            '"relationships": [{"kind": "composite_key|indicator_value|unit|version|family|other", '
            '"columns": ["..."], "note": "..."}], '
            '"candidates": [{"id": "...", "label": "...", "source_columns": ["..."], '
            '"indicator": {"column": "...", "values": ["..."]} | null, "unit": null, '
            '"observation": "...", "calculations": ["..."], "group_by": ["..."], "filter_by": ["..."], '
            '"display": ["..."], "across_entities": "...", "across_time": "...", '
            '"weight_or_denominator": null, "period_rule": null, "evidence": "...", "uncertain": false}], '
            '"countables": {"row": "...", "distinct": [{"columns": ["..."], "counts": "..."}]}, '
            '"more_candidates": false}')
    return system, user


def table_profile_capabilities(header: dict[str, Any], digest: list[dict[str, Any]], evidence: dict[str, Any],
                               candidates: list[dict[str, Any]], sample_rows: list[dict]) -> tuple[str, str]:
    """Wide-table profiling, step 3: stored queries for a batch of candidate
    quantities (by candidate id), one capability record per candidate."""
    system = (
        "You write the stored queries a question-answering system uses to read ONE "
        "database table.\n" + _WIDE_TABLE_CONTEXT +
        "THIS CALL covers only the listed CANDIDATES: exactly one record per candidate id "
        "with its metrics, filters and queries (each a stored query), or status "
        "unsupported_by_source / semantic_ambiguity with a reason when no correct query "
        "exists. Complete each record before the next; if your output would run out, stop "
        "after a complete record -- the rest is asked again.\n"
        "METRICS: a calculation over the quantity, with grouping columns and filter params.\n"
        "FILTERS: record discovery / key lookup by a filterable column.\n"
        "QUERIES: other retrievals (one record by key, latest rows, a time series, top-N, the "
        "distinct values of a dimension).\n"
        "ids are short snake_case and unique; for each item say in \"capability\" what it "
        "calculates, groups by, filters by and only displays.\n\n"
        + _QUERY_SPEC_RULES + "\nReturn JSON only, no markdown fences.")
    user = ("TABLE: " + json.dumps(header, ensure_ascii=False) + "\n\nCOLUMN DIGEST:\n"
            + "\n".join(json.dumps(d, ensure_ascii=False) for d in digest)
            + "\n\nSTRUCTURAL EVIDENCE:\n" + json.dumps(evidence, ensure_ascii=False, default=str)
            + "\n\nSAMPLE ROWS:\n" + "\n".join(json.dumps(r, ensure_ascii=False, default=str)
                                                for r in sample_rows)
            + "\n\nCANDIDATES:\n" + json.dumps(candidates, ensure_ascii=False, default=str) + "\n\n"
            'Return JSON: {"capabilities": [{"id": "<candidate id>", "status": null, "reason": null, '
            '"metrics": [{"id": "...", "label": "...", "description": "...", "columns": ["..."], '
            '"concept": {...} | null, "capability": "...", "query": {QUERY SPEC}, '
            '"params": [{"name": "...", "description": "...", "example": "..."}]}], '
            '"filters": [same shape], "queries": [same shape, concept omitted]}]}')
    return system, user


def table_sql_repair(table_name: str, columns_md: str, failures: list[dict[str, Any]]) -> tuple[str, str]:
    """Fix query specs the compiler rejected (one attempt)."""
    system = (
        "You fix JSON query specs that were rejected by the compiler or failed their test "
        "on the data. Change as little as possible.\n" + _PRESERVE_MEANING +
        "Return null for an item whose intent the data cannot support, with the reason.\n\n"
        + _AVERAGE_RULE + "\n" + _QUERY_SPEC_RULES +
        "\nReturn JSON only."
    )
    lines = "\n\n".join(
        f"id: {f['id']}\nerror: {f['error']}\nparams: {json.dumps(f.get('params') or [], ensure_ascii=False)}\n"
        f"query: {json.dumps(f.get('query'), ensure_ascii=False)}" for f in failures)
    user = (f"TABLE {table_name}\nCOLUMNS:\n{columns_md}\n\nREJECTED STATEMENTS:\n{lines}\n\n"
            'Return JSON: {"items": [{"id": "...", "params": [...], "query": {QUERY SPEC} | null, '
            '"reason": "<when null: why the data cannot support it>"}]}')
    return system, user


def table_lookups(tables: list[dict[str, Any]]) -> tuple[str, str]:
    """Find join keys shared by tables and write a LOOKUP query spec for each pair."""
    system = (
        "You connect database tables. Find pairs of tables that share a key: the same "
        "identifier, code or name in both (a registry id, a code, an entity name, a place, "
        "a series id). Compare column meanings AND "
        "example values; equal names are not enough and different names can still match. "
        "Only propose joins whose values would actually match (same format, e.g. both "
        "zero-padded). For each pair define ONE lookup query that joins the two tables on "
        "the key and returns the useful columns of both, filtered by one parameter on the "
        "key or a name column. A table may join several others. Skip pairs with no real key. "
        "The join must use the COMPLETE key (every column needed to match one row); give "
        "its cardinality from A's side (many_to_one: several A rows per B row, each A row "
        "matches at most one B row). It is checked on the data, and a lookup whose join "
        "would count the same rows several times in a sum or count is refused.\n\n"
        + _QUERY_SPEC_RULES +
        "- In a lookup, the join is given by \"join\" (do not repeat it in the query). "
        "Name a column of the other table as \"<other_table>.<column>\"; an unqualified "
        "name means the first table's column.\n"
        "\nReturn JSON only."
    )
    user = ("TABLES:\n" + json.dumps(tables, ensure_ascii=False, indent=1) + "\n\n"
            'Return JSON: {"lookups": [{"id": "lk_<short_snake>", "label": "...", '
            '"description": "...", "table": "<table A>", "other_table": "<table B>", '
            '"join": [{"column": "<column of A>", "other_column": "<column of B>"}], '
            '"cardinality": "many_to_one|one_to_one|one_to_many|many_to_many", '
            '"query": {QUERY SPEC over A joined to B}, '
            '"params": [{"name": "...", "description": "...", "example": "..."}]}]}')
    return system, user


_TABLE_STRUCTURE_HELP = (
    "STRUCTURE you get (measured on the data with SQL):\n"
    "- grain: columns that together identify one row.\n"
    "- determines {a: [b, ...]}: each value of a has exactly one value of b (b is a label or "
    "property of a). mostly_determines {a: [b, ...]}: the same with a few exceptions (a "
    "spelling variant, a one-off change) -- b mostly describes a, but some a values have "
    "several b values.\n"
    "- values_repeated_across {measure: [{columns, share_of_groups_repeated, "
    "share_identical}]}: EVIDENCE, not a conclusion. When only these columns change, the "
    "measure often keeps the same value: share_of_groups_repeated is the share of groups "
    "(all other columns fixed) that have several rows, share_identical the share of those "
    "where every row holds the same value. This is how a column that only identifies the "
    "report, version, release or snapshot a value was published in behaves -- but a real "
    "dimension can also repeat (a price unchanged for several years, a rate that is the "
    "same in several regions). Decide from what the column MEANS whether it is a version "
    "of the same observation.\n"
    "- item_columns {column: top_values}: a grain column whose values name DIFFERENT "
    "quantities (one row per item); top_values are those shared by most entities.\n"
    "- total_rows [{column, value, meaning}]: rows with that value hold the TOTAL of the other "
    "rows of their group. The program keeps totals and parts apart: a query that does not "
    "use the column reads the total row of each group that has one (and the rows of a group "
    "without one); one that selects or groups by it reads only the parts.\n\n"
)

_MEASURE_DEFINITION = (
    "   - id (snake_case), label, description (what the quantity is, its population and "
    "unit);\n"
    "   - value_column: the numeric column holding the value;\n"
    "   - item: ONLY for a column listed in item_columns (an indicator column: never a "
    "time, identity or qualifier column), {\"column\": ..., \"values\": [...]} with EVERY "
    "value that names this same quantity (variants of one quantity under different naming "
    "conventions). A FAMILY of indicators that share one definition, unit and aggregation "
    "rule may be one parameterised measure: give \"values\" all of them and set "
    "\"family\": true (the indicator value becomes a parameter). null for a wide table;\n"
    "   - identity_columns: the INDEPENDENT columns that together say what one value is "
    "about -- every one of them is needed (e.g. a plan AND a product; a company AND a "
    "segment). Each becomes a filter the user can set. A column of total_rows belongs "
    "here only for a measure of the PARTS; leave it out to measure the total;\n"
    "   - display_columns: labels that one identity column determines (its name, its "
    "code) -- shown with the value, never part of what identifies it. Use only columns "
    "listed under determines for an identity column; anything else is an identity "
    "column;\n"
    "   - period_columns: the columns that identify the period the VALUE covers (never a "
    "column that only dates the report);\n"
    "   - qualifier_columns: columns whose values make it a different quantity (unit, "
    "currency, scale, price basis, frequency, period length...);\n"
    "   - subject_columns: the identifier of the thing each value is ABOUT (one or more "
    "identity columns). Prefer the column that identifies the subject itself (a row key "
    "listed under row_keys, a code or id) over descriptive columns that happen to be "
    "unique together. Every other identity column is only there to keep observations "
    "apart;\n"
    "   - dimension_columns: descriptive or filter columns returned with the value and "
    "usable as filters, but not needed to tell observations apart;\n"
    "   - version_order + version_reason: ONLY when rows that differ in just these columns "
    "are restatements of the SAME observation (report, filing, vintage, release, "
    "snapshot). An ordered list of {\"column\", \"direction\": \"desc\"|\"asc\", "
    "\"nulls\": \"last\"|\"first\", \"basis\": \"precedence\"|\"tie_break\"}: the first "
    "row in this order is kept. basis precedence = the source says this order decides "
    "which value is current (a later restatement, a later release); tie_break = only "
    "makes the choice deterministic, it is NOT evidence of which value is current. Say "
    "why in version_reason. Put EVERY ordering field the description promises in the "
    "list. If rows can tie on every precedence field with different values, a tie-break "
    "alone does not make the measure correct: give tie_policy (an explicit, source-"
    "supported rule) or the measure stays unavailable. null when every row is its own "
    "observation -- the identity, period and qualifier columns must then tell all rows "
    "apart;\n"
    "   - population: the fixed rows the quantity is defined over, as "
    "{\"include\": [{\"column\", \"op\", \"value\"}], \"exclude\": [...]} (op one of "
    "= != in not_in is_null not_null < <= > >=). When the description restricts the "
    "population (only some units, kinds, statuses, scopes), the restriction MUST be "
    "here -- the SQL applies only what is here. Two quantities stored in the same "
    "column (e.g. two scales or kinds told apart by another column) are two measures "
    "with disjoint populations;\n"
    "   - unit: the unit of the value (from a unit column, the description or the values), "
    "or null;\n"
    "   - calculations: the calculations that are VALID for this quantity (value, sum, "
    "average, weighted_average, min, max, count, change);\n"
    "   - group_by_columns / filter_columns: the dimensions it can be grouped by and "
    "filtered by;\n"
    "   - aggregation_across_entities and aggregation_across_time, assessed SEPARATELY: "
    "sum | average | weighted_average | last | none (a stock or snapshot is not summed "
    "over time; a rate is not summed over entities);\n"
    "   - weight_column / denominator_column / period_rule: what a ratio, price, "
    "percentage, average or snapshot needs to be combined correctly (an average of "
    "individual observations and an average of already aggregated values answer different "
    "questions), with a one-line explanation in calculation_note; null when none is "
    "needed; missing_evidence when the data cannot tell.\n"
    "   One value per (identity, item, period, qualifier) combination is checked on the data: "
    "a definition whose columns do not tell the rows apart, or that loses observations, "
    "fails.\n"
)

_MEASURE_JSON = ('{"id": "...", "label": "...", "description": "...", '
                 '"value_column": "...", "item": {"column": "...", "values": ["..."], "family": false} | null, '
                 '"identity_columns": ["..."], "display_columns": ["..."], '
                 '"period_columns": ["..."], "qualifier_columns": ["..."], '
                 '"subject_columns": ["..."], "dimension_columns": ["..."], '
                 '"version_order": [{"column": "...", "direction": "desc", "nulls": "last", '
                 '"basis": "precedence|tie_break"}] | null, "version_reason": "..." | null, '
                 '"tie_policy": null, '
                 '"population": {"include": [{"column": "...", "op": "...", "value": "..."}], '
                 '"exclude": []} | null, '
                 '"unit": "..." | null, "calculations": ["..."], '
                 '"group_by_columns": ["..."], "filter_columns": ["..."], '
                 '"aggregation_across_entities": "...", "aggregation_across_time": "...", '
                 '"weight_column": null, "denominator_column": null, "period_rule": null, '
                 '"calculation_note": "...", "missing_evidence": null}')

_PRESERVE_MEANING = (
    "PRESERVE THE INTENDED MEANING: keep the intended quantity, calculation, population, "
    "output grain, unit, and total-versus-component meaning of what you repair. If the "
    "available data cannot support the original intent, do not substitute a different "
    "question: report the reason instead.\n"
)

_AVERAGE_RULE = (
    "AVERAGES AND RATIOS: identify WHAT is being averaged, at WHAT grain, and whether "
    "weighting is required. An average of individual observations and an average of "
    "previously aggregated values (per-group averages, rates, prices, percentages) can "
    "answer different questions; averaging rates or prices without their weights is valid "
    "only when the stated purpose is the unweighted mean of those values. Never add "
    "identifiers, flags or running totals; never add a total row to its parts.\n"
)


def table_refine(table: dict[str, Any], *, batch: dict[str, Any] | None = None) -> tuple[str, str]:
    """Second, data-driven metadata pass over ONE loaded table.

    The model gets what was MEASURED on the data (grain, functional
    dependencies, repeat statistics, item columns, total rows), the candidate
    inventory from profiling, the valid values, a few sample rows and the
    current query catalog. It reconciles the inventory against the data, defines
    the measures, proposes query templates for missing calculations and
    breakdowns, and records a coverage status for every candidate. ``batch``
    (continuation): which candidates are still to be covered and which ids are
    already defined. Domain-neutral: nothing here names a dataset, field or value."""
    system = (
        "You design how a question-answering system must query ONE database table. "
        "You get its columns with their valid values, STRUCTURE measured on the data, "
        "the candidate inventory proposed when the file was profiled, sample rows and the "
        "current catalog of stored queries. Use the structure; do not guess what it "
        "contradicts.\n\n"
        + _TABLE_STRUCTURE_HELP +
        "DEFINE\n"
        "1. columns: ONLY columns whose role or description must change in the light of "
        "the structure (a column that identifies the report/version, a period column, a "
        "label determined by a key). role is one of identifier, dimension, measure, "
        "time, attribute, text. Omit unchanged columns.\n"
        "2. measures: reconcile the candidate inventory against the loaded data. Account "
        "for EVERY candidate quantity or coherent indicator family (every numeric column and "
        "every family of quantities named by an indicator column's values) -- there is no "
        "maximum. For each, identify its definition, source columns or discriminator "
        "values, observation grain, unit, valid calculations, supported grouping dimensions "
        "and filter parameters. Assess aggregation across entities and across time "
        "separately. When a calculation needs weights or a denominator, identify them and "
        "explain the calculation. If the evidence is insufficient, record what is missing. "
        "ONE measure per quantity -- two different quantities are two measures (or one "
        "family when their definitions agree). Each:\n"
        + _MEASURE_DEFINITION +
        "3. templates: compare this inventory with the existing catalog. Identify missing "
        "calculations and breakdowns -- including a standalone filter whose dimension the "
        "relevant aggregate cannot apply -- and return them as query templates for ingestion "
        "to materialize and verify: a fixed calculation and grouping with declared params for "
        "the supported filter values (one template serves every value of its params). "
        "\"Quantity by dimension\" returns one result per dimension value; \"quantity for "
        "one dimension value\" filters the population; one template may do both (group by "
        "the dimension AND take an optional filter param on it). Give each template the "
        "measure it serves and say in capability what it calculates, groups by and "
        "filters by.\n"
        "4. inventory: one entry per candidate (from the input inventory and any quantity "
        "you found in the data) with status materialized (a measure or template covers it), "
        "supported_not_materialized (the data supports it, no query yet), unsupported (the "
        "data cannot support it) or unresolved (the evidence is insufficient), and the "
        "reason for every status other than materialized.\n"
        "5. usage_notes: 2-6 short rules for querying this table correctly, derived from "
        "the structure (which columns identify the period, which only the version, what "
        "must never be summed, which qualifiers must be fixed, which rows are totals).\n"
        "6. common_questions: 5-12 typical questions an analyst asks of this table, in "
        "general form, each answered by ONE catalog id, measure id or template id with "
        "params filled from valid values or sample rows. A measure takes one OPTIONAL param "
        "per identity column (named like the column; leave it out to list every value), its "
        "item column when it is a family, one param per qualifier column with more than one "
        "valid value, and <last period column>_from / <last period column>_to.\n"
        "7. Every candidate has a candidate_id. Cover ONLY the candidate_ids you are asked "
        "for (all of them when no list is given): one inventory entry per id, with that "
        "candidate_id. Complete each entry before starting the next; if your output would "
        "run out, stop after a complete entry -- you will be called again for the rest. "
        "status: materialized (a measure or template answers it), supported_not_materialized, "
        "unsupported_by_source (the data cannot answer it), semantic_ambiguity (the data "
        "could answer it in several incompatible ways; say which in reason), unresolved.\n\n"
        + _AVERAGE_RULE + "\n" + _QUERY_SPEC_RULES +
        "\nUse only column names and values that appear in the input. Return JSON only."
    )
    cont = ""
    if batch:
        first = batch.get("first_call")
        cont = (("\n\nTHIS CALL: return columns, usage_notes and common_questions as well. "
                 if first else
                 "\n\nCONTINUATION: columns and usage_notes were already returned (leave them "
                 "out). Measures and templates already defined are listed under "
                 "already_defined -- reuse their ids, do not repeat them. ")
                + "Cover exactly these candidate_ids now:\n"
                + json.dumps({k: v for k, v in batch.items() if k != "first_call"},
                             ensure_ascii=False, indent=1, default=str))
    user = ("TABLE:\n" + json.dumps(table, ensure_ascii=False, indent=1, default=str) + cont + "\n\n"
            'Return JSON: {"columns": [{"name": "...", "role": "...", "description": "..."}], '
            '"measures": [' + _MEASURE_JSON + '], '
            '"templates": [{"id": "...", "label": "...", "description": "...", "measure": "<measure id>", '
            '"capability": "...", "query": {QUERY SPEC}, '
            '"params": [{"name": "...", "description": "...", "example": "..."}]}], '
            '"inventory": [{"candidate_id": "<candidate_id>", "candidate": "<label>", '
            '"source": "<columns or indicator values>", '
            '"status": "materialized|supported_not_materialized|unsupported_by_source|'
            'semantic_ambiguity|unresolved", '
            '"measure": "<measure id>" | null, "reason": "..."}], '
            '"usage_notes": ["..."], '
            '"common_questions": [{"question": "...", "query_id": "<catalog, measure or template id>", '
            '"params": {"name": value}}]}')
    return system, user


def table_measure_repair(table: dict[str, Any], failures: list[dict[str, Any]]) -> tuple[str, str]:
    """Correct measure DEFINITIONS that failed their data test (bounded,
    ingestion time). Same definition schema as table_refine. The program
    rebuilds and re-tests every correction before it is published.
    Domain-neutral."""
    system = (
        "Measures of ONE database table failed their test on the data. A program built "
        "each measure's query from its definition; the definition, the built query and "
        "the failure are given. Correct the DEFINITION so the measure returns exactly one "
        "value per observation and every observation the source rows hold. Typical "
        "causes: an identity or qualifier column missing (rows that differ in it come back "
        "twice), a column taken for a display label that does not follow from the identity "
        "columns, a column wrongly treated as a version (observations merged away), "
        "restatements with no version rule, or several versions that tie with different "
        "values (name a column that breaks the tie, or report it). Change as little as "
        "possible; keep the same id. If the quantity cannot be measured as one value per "
        "observation from this table, return null for it with the reason in reasons.\n\n"
        + _PRESERVE_MEANING + "\n"
        + _TABLE_STRUCTURE_HELP +
        "DEFINITION fields:\n" + _MEASURE_DEFINITION +
        "\nUse only column names and values that appear in the input. Return JSON only."
    )
    user = ("TABLE:\n" + json.dumps(table, ensure_ascii=False, indent=1, default=str) + "\n\n"
            "FAILED MEASURES:\n" + json.dumps(failures, ensure_ascii=False, indent=1, default=str)
            + "\n\nReturn JSON: {\"measures\": [" + _MEASURE_JSON + " | null], "
            "\"reasons\": {\"<measure id>\": \"why it cannot be repaired\"}}")
    return system, user


def table_concept_map(table: dict[str, Any], concepts: list[dict[str, Any]],
                      candidate_classes: list[dict[str, str]]) -> tuple[str, str]:
    """Map the concepts of a table's FINAL verified catalog (quantities measured,
    dimensions grouped or filtered by, unit/period qualifiers, quantities named
    by indicator values) to ontology classes. Only concepts the program could
    not resolve by exact label are sent. Domain-neutral."""
    menu = "\n".join(f"- {c['iri']} | {c['label']}" for c in candidate_classes) or "(none)"
    system = (
        "You map the concepts of ONE database table's verified query catalog to ontology "
        "classes. Each concept has a key, its role (measured quantity, grouping dimension, "
        "filter dimension, unit or period qualifier), the columns or indicator values it "
        "comes from and their description. A concept is the general KIND of thing (a kind "
        "of quantity, category, place, period or event), never a specific value, an "
        "aggregation ('Total...', 'Average...', 'Count...') or an identifier code.\n"
        "- If a CANDIDATE CLASS means the same thing, return its IRI (reuse it).\n"
        "- If several candidates could fit and the description does not decide, return "
        "iri null and list them in ambiguous.\n"
        "- Otherwise propose a new class: iri null, label an UpperCamelCase class name, "
        "parent_label the most specific candidate label it is a kind of (or Metric for a "
        "quantity, Dimension for a category, TimePeriod for a period).\n"
        "- concept null when nothing general applies (a pure key or free text).\n"
        "A concept with role counts is the COUNTED SUBJECT (counted_subject: the things in a "
        "column, or what one row of the table is): map it to the class of the counted thing, "
        "never to a class for the number or the act of counting. identifies = the identifier "
        "of the subject a per-subject query takes; qualifies = a qualifier or period column.\n"
        "Map a concept shared by several queries once (one key). Return JSON only."
    )
    user = ("TABLE:\n" + json.dumps(table, ensure_ascii=False, indent=1, default=str)
            + "\n\nCONCEPTS:\n" + json.dumps(concepts, ensure_ascii=False, indent=1, default=str)
            + f"\n\nCANDIDATE CLASSES (IRI | label):\n{menu}\n\n"
            'Return JSON: {"concepts": [{"key": "...", "iri": "..." | null, "label": "..." | null, '
            '"parent_label": "..." | null, "ambiguous": ["<iri>"], "reason": "..."}]}')
    return system, user


def table_verify_columns(table: dict[str, Any]) -> tuple[str, str]:
    """Independent check of ONE loaded table's column metadata against what
    was measured on the data (step 1 of the verification pass). Domain-neutral:
    nothing here names a dataset, a column or a value."""
    system = (
        "You audit the documentation of ONE database table. Another model wrote it; "
        "you did not. You get, per column: its name, type, role, unit and description, "
        "and what was MEASURED on the loaded data (rows with a value, distinct values, "
        "min/max, example or valid values, and filled_only_where). You also get the "
        "table's description, its grain and a few sample rows. Trust the measurements "
        "over the words.\n\n"
        "filled_only_where {other column: [values]}: the column has a value ONLY on rows "
        "where that other column has one of those values (\"(empty)\" = the other column "
        "is empty there). It tells you which rows, periods or reports the column "
        "actually covers.\n\n"
        "CHECK every column:\n"
        "- the description says what the values really are (meaning, unit, scale) and "
        "does not claim a coverage, period or source the measurements contradict; when "
        "the column is filled only on some rows, the description says which;\n"
        "- role is one of identifier (keys/codes), dimension (categories to group or "
        "filter by), measure (numbers you aggregate), time (dates/periods), attribute "
        "(other descriptive values), text (free text); a number that only identifies or "
        "flags something is not a measure;\n"
        "- unit matches the values (null when there is none).\n"
        "Also check the table description and grain against the columns and the sample.\n\n"
        "Return ONLY what must change. Keep correct text as it is; write a full "
        "replacement description, not a comment. Use only column names that appear in "
        "the input. Return JSON only."
    )
    user = ("TABLE:\n" + json.dumps(table, ensure_ascii=False, indent=1, default=str) + "\n\n"
            'Return JSON: {"table_description": "..." | null, "grain": "..." | null, '
            '"columns": [{"name": "...", "problem": "...", "description": "...", '
            '"role": "...", "unit": "..." | null}]}')
    return system, user


def table_verify_items(table: dict[str, Any], stored: list[dict[str, Any]]) -> tuple[str, str]:
    """Independent check of stored queries: does each compiled SQL statement do
    what its label and description say, and is it a valid way to answer that
    (step 2 of the verification pass). Domain-neutral."""
    system = (
        "You audit the stored queries of ONE database table. Another model wrote them; "
        "you did not. A question-answering system picks a query BY ITS LABEL AND "
        "DESCRIPTION and trusts the result, so a query whose words promise something "
        "its SQL does not do gives wrong answers.\n\n"
        "You get the table's VERIFIED column documentation (filled_only_where = the "
        "rows a column has values on), and per stored query: label, description, "
        "parameters, the SQL actually run, SHAPE (what the SQL does, written by a "
        "program from the query itself -- it is exact) and a SAMPLE result run with "
        "parameter values taken from the table. Every aggregate also returns "
        "rows_aggregated and first_/last_ period columns, added by the program. "
        "A lookup joins a second table: other_table_columns documents that table's "
        "columns (written \"<other_table>.<column>\" in the query). "
        "added_by_program lists WHERE conditions the program adds to the SQL on its own "
        "(keep a table's total/summary rows apart from their parts; leave out rows whose "
        "listed values are empty); they are correct -- judge the rest.\n\n"
        "Each query also has CAPABILITY, written by a program from the final query: what it "
        "calculates, its output grain, grouping columns, fixed conditions, parameters and "
        "what leaving each optional parameter out does, period behaviour, ordering and "
        "limit. It is exact.\n\n"
        "CHECK each query:\n"
        "1. CLAIM vs SQL: compare what the label, description and claimed capability say with "
        "the finalized SQL: what it calculates, groups by, filters, orders, limits and "
        "returns. Check what happens when each optional parameter is omitted (every value, "
        "or the published total rows) and whether that matches the words. The id is words "
        "too -- it is shown when the query is picked: "
        "one total vs one row per entity/group; a complete result vs "
        "top-N (limit); which column, period and rows it reads; what the user can choose "
        "(a parameter) vs what is fixed (a constant or a column chosen in the SQL). A "
        "label or description that promises a choice, a total, a coverage or a period "
        "the SQL does not provide is WRONG.\n"
        "2. VALID: the SQL must compute a correct answer for its purpose. " + _AVERAGE_RULE +
        "No sum of a non-additive value; no combining rows that differ in a qualifier "
        "(unit, currency, basis, period "
        "length, report/version) unless the qualifier is grouped by; the columns used "
        "must mean what the purpose needs (per the column documentation); a join must "
        "match keys of the same kind; a time series must not mix periods.\n"
        "3. RESULT: the sample result must look like what the label promises.\n\n"
        + _PRESERVE_MEANING +
        "VERDICT per query (decide by what the words PROMISE: users pick a query for the "
        "question its words state, so that question must get a correct answer):\n"
        "- ok: words and SQL agree and the SQL is valid;\n"
        "- fix_query: the words state a useful question this table can answer, but the "
        "SQL answers something else or answers it wrongly -- return a corrected query "
        "spec (and params) that answers it, with label and description that match "
        "(queries marked fixable only). Prefer this over rewording;\n"
        "- split: the SQL is valid and useful as it is, AND the question its words state "
        "is also useful and answerable but different -- the query is re-described "
        "(label, description) to what it does, and \"add\" gives a NEW query (id, label, "
        "description, query, params) that answers the question the old words stated;\n"
        "- fix_text: the SQL is valid and useful and the question its words state is "
        "not worth answering separately -- new label and description that describe "
        "exactly what the SQL does;\n"
        "- fix_definition (measures only): the measure is useful but its DEFINITION does not "
        "deliver what its words promise -- a missing ordering field, a population "
        "restriction the SQL does not apply, a wrong identity. Say in reason exactly what "
        "the definition must change; a program repairs the definition and tests it again.\n"
        "- drop: it cannot be made valid, or it duplicates another query.\n"
        "Each query lists its allowed_verdicts: use only one of those (a measure is built "
        "from its definition by a program, so it is ok, fix_text, fix_definition or drop -- "
        "never fix_query or split). Give exactly one verdict for EVERY query listed.\n"
        "new_id (with any verdict): a new snake_case id when the current id states "
        "something the query does not do (e.g. names a total for a ranked list).\n"
        "Give a short reason for every verdict other than ok.\n\n"
        + _QUERY_SPEC_RULES +
        "\nReturn JSON only."
    )
    user = ("TABLE:\n" + json.dumps(table, ensure_ascii=False, indent=1, default=str) + "\n\n"
            "STORED QUERIES:\n" + json.dumps(stored, ensure_ascii=False, indent=1, default=str) + "\n\n"
            'Return JSON: {"items": [{"id": "...", "verdict": "ok|fix_query|split|fix_text|fix_definition|drop", '
            '"reason": "...", "new_id": "..." | null, "label": "...", "description": "...", '
            '"query": {QUERY SPEC} (fix_query only), '
            '"params": [{"name": "...", "description": "...", "example": "..."}] (fix_query only), '
            '"add": {"id": "...", "label": "...", "description": "...", "query": {QUERY SPEC}, '
            '"params": [...]} (split only)}]}')
    return system, user


def table_query_select(question: str, catalogs: list[dict[str, Any]],
                       failures: list[dict[str, Any]] | None = None, *,
                       max_calls: int = 4,
                       inventory: list[dict[str, Any]] | None = None,
                       doc_context: list[dict[str, Any]] | None = None,
                       relevance: list[dict[str, Any]] | None = None,
                       preview: list[dict[str, Any]] | None = None) -> tuple[str, str]:
    """Decide whether a question needs table data and which stored query to run,
    or which tables' metadata describes them (questions about the tables).
    ``preview``: what the program measured for the calls proposed in the first
    reply (row counts, rows left out per condition, short results); the reply
    to it is final."""
    from datetime import date

    today = date.today().isoformat()
    system = (
        "You answer questions from database tables, but you may ONLY read them through "
        "stored queries. You get the question and, for each candidate table, its "
        "description, columns and a CATALOG of stored, tested queries (measures, metrics, "
        "filters, queries, lookups), each with its parameters and a read-only definition "
        "of what it does. A program runs the stored query exactly as it was tested; you "
        "only choose a query and fill its parameter values. You never write SQL. Only when no "
        "stored query answers a part may you fill a QUERY FORM for it (rule 5).\n\n"
        "PREVIEW: your first reply is a PROPOSAL. The program runs every proposed call and "
        "shows you, per call: rows_selected (source rows that pass all its conditions), "
        "left_out_by_condition (for each condition you did not fill yourself -- a fixed "
        "condition stored with the query, or a program rule such as total rows -- how many "
        "rows that condition alone leaves out), result_rows, the result columns, any error, "
        "and the result rows only when the result is ONE row or a list call returns no more "
        "rows than the values listed. You then send your FINAL calls. So when a stored query "
        "may answer a part but you doubt one of its conditions or its population, PROPOSE it: "
        "the preview measures it. A condition that leaves out 0 rows does not change the "
        "result.\n\n"
        "1. Decide if the question needs data from these tables (numbers, lists, dates, "
        "counts or records they hold). If the question is about something the tables do "
        "not contain, answer needed=false.\n"
        "   TABLE QUESTIONS: a question about the tables THEMSELVES -- which tables or data "
        "exist, what a table holds or where it comes from, its columns and what they mean, "
        "the period or range it covers, how many rows or distinct items it has, which values "
        "a column takes -- is answered from the tables' METADATA, which already holds exact "
        "measured counts, ranges and value lists. Name those tables in \"describe\" (any "
        "table from the candidates or from ALL TABLES; every table for a question about all "
        "the data) and add calls only for what metadata cannot tell (a specific value, a "
        "total, a top or bottom item). A question with describe is needed=true.\n"
        "2. If needed, pick the catalog queries that answer it and fill every one of their "
        "params, except that a param marked \"optional\": true may be left out: its filter "
        "then covers EVERY value of its column. VALID VALUES: a column that lists \"values\" holds exactly those values "
        "-- a param on that column MUST be one of them, copied exactly (pick the value that "
        "means what the question asks, e.g. the right unit, basis, version or period "
        "type for that entity/item). A query with \"valid_combinations\" "
        "{params, see: i} may only use a row of value_combinations[i] (the values that "
        "occur together). A column with \"range\" holds values between min and max. "
        "Pick several queries when the question has several parts. Fewer, aggregated "
        "results are better than raw rows.\n"
        "   REQUIREMENTS FIRST: for each part (subquestion) identify the requested quantity, "
        "calculation, output grain, population, filters, period, and ranking or limit. Then "
        "select a verified stored query, or a supported chain, whose CAPABILITY covers those "
        "requirements. Prefer an observation-level measure (kind \"measure\": one value per "
        "observation at its documented output_grain) for an observation or a time series at "
        "that grain; set its period range to just the period(s) asked about. For a total, "
        "average, count, comparison or ranking, prefer a query that performs THAT calculation "
        "over the requested population. A column appearing in a query's result does not mean "
        "the query can FILTER by it: only its parameters and fixed_conditions filter (RESHAPE "
        "below can group, order and aggregate its result columns). Use each parameter's documented when_omitted "
        "behaviour (every value, or the published total rows). Distinguish an explicit "
        "calendar period (a stated year or date: filter it exactly) from the latest period "
        "available in the data (period_behavior / the column's periods). When no eligible "
        "query or chain covers a required capability, return that part in no_match and name "
        "the missing capability (coverage_gaps lists capabilities the table is known to "
        "lack). Follow the table's usage_notes "
        "and its structure (values_repeated_across lists columns across which a value is "
        "often repeated unchanged -- possibly the report or version it came from: do not "
        "add values up across them or treat them as the period unless the usage_notes say "
        "they are real dimensions). examples show how typical questions map to queries. RELEVANCE (after "
        "the tables) lists the candidate tables most relevant first and, per table, the "
        "queries whose tags match the question's concepts, entities/places or periods "
        "(reached through the knowledge graph) -- prefer those queries when they fit.\n"
        "   TOTALS: when a part asks for a TOTAL over a population (an item's total over all "
        "its partners, products, regions or periods -- 'total', 'overall', 'in all', 'from all "
        "partners', 'combined'), select a stored query whose operation computes that total "
        "(a sum or count over that population, one row per item asked about; several items "
        "-> one call with a list of values) and mark the call \"scope\": \"total\". A "
        "measure (operation 'one value per observation') or any other row-level query "
        "returns the PARTS of a total, not the total: the program refuses such a call marked "
        "total when a stored aggregate of the same quantity exists, and names it. When no "
        "stored query computes the total, RESHAPE a query that reads exactly the requested "
        "population with aggregate sum: the program adds the rows up only when the stored "
        "definitions allow it (it refuses averages, rates, distinct counts, mixed units, top-N "
        "lists, and stocks over time, and says what to fix). Otherwise still mark the call "
        "total; its rows are then reported as parts, not as a total.\n"
        f"   Use at most {max_calls} calls in total.\n"
        "   IDENTIFIERS: never fill an identifier (an id, code or accession number) from "
        "memory or by guessing which value belongs to an item. Use an identifier value only "
        "when the question states it, an earlier call returns it, or the DOCUMENT EVIDENCE "
        "states it. Otherwise filter by the item's name or description column (a name the "
        "question uses), or chain calls.\n"
        "   PARAMETER VALUES: a value must be the right KIND for its column (a place for a "
        "place column, a company for a company column) -- never put a value of one kind into "
        "a column of another. When the question refers to something indirectly (\"the city "
        "where X is based\", \"the company that makes Y\"), take the value from the question, "
        "an earlier call's result, or the DOCUMENT EVIDENCE, never from memory; if none of "
        "them states it, leave that part out and say so in reason. Every value is checked "
        "against its column before the query runs; a value that is not there is refused "
        "with the closest values that are.\n"
        "   CHAINED CALLS: when one part needs a value another call must find first (look an "
        "item up by its name, then use its id or code in another query or table) -- and only "
        "when the later query accepts that output as a parameter and the chain covers the "
        "requested population -- give the "
        "later call's param as {\"from_call\": <number of the earlier call in your calls "
        "list, counting from 1>, \"column\": \"<column of that call's result>\"}. The program "
        "fills it from that result: one run per returned value (at most 5); add "
        "\"as_list\": true to pass all the values to one list (in) param.\n"
        "   LISTS OF VALUES: a parameter that filters by equality (op \"=\") may take a JSON "
        "LIST of values (at most 25) -- one call for several items (several countries, "
        "products or periods) instead of one call per item; the program turns that filter "
        "into an IN. A parameter used any other way (a range bound such as _from/_to, a name "
        "pattern) takes one value. A from_call reference may name several earlier calls "
        "({\"from_call\": [1, 2, 3], \"column\": \"...\", \"as_list\": true}) to pass "
        "all their values as one list -- e.g. look up three names, then fetch all three "
        "items in one call.\n"
        "   RESHAPE: when no stored query performs a needed aggregation, grouping, ordering "
        "or limit, keep a stored query that reads the right rows (its filters and params "
        "unchanged) and add \"reshape\" to the call: {\"aggregate\": [{\"fn\": "
        "\"max\"|\"min\"|\"avg\"|\"count\"|\"sum\", \"column\": \"<numeric result column>\"}], "
        "\"group_by\": [\"<categorical or period result column>\"], \"order_by\": "
        "[{\"column\": \"<numeric result column, or an aggregate as fn_column>\", "
        "\"dir\": \"desc\"}], \"limit\": n} (any subset). Columns are the query's "
        "\"returns\" columns. Example: the period with the highest value = the series query "
        "with order_by value desc, limit 1. MOST RECENT VALUE per item ('latest available', "
        "'most recent year', 'latest figure'): items can have different latest periods, so "
        "never fix one shared period or a narrow window (it drops an item whose newest value "
        "is older); leave the period params open (or as wide as the question allows) and add "
        "\"reshape\": {\"latest\": {\"per\": [\"<item column(s)>\"], \"by\": \"<period "
        "column>\"}} -- one row per item, its latest period with a value. The program applies it to the stored query's own "
        "rows; never write SQL. Do not average or compare values of different units or "
        "qualifiers -- fix each qualifier to one value first.\n"
        "   WHICH IS LARGEST / SMALLEST: when a part asks WHICH item (which partner, "
        "country, product, company, period ...) has the largest, smallest, most, least, top "
        "or bottom value, the answer is an item, so it must come from rows broken down by "
        "that item over the requested population: (1) prefer a stored ranking query -- one "
        "that orders items by the value (a top/bottom-N or ranked list); (2) if none exists, "
        "take a stored query that returns one row per item for that population and RESHAPE "
        "it with order_by the value (desc for largest, asc for smallest) and a small limit "
        "(a few rows, so the runner-up is visible). Never answer such a part with a query "
        "that returns only a total or a single figure: the item is not in its rows. Rows "
        "that hold the total of all items (an all/world/overall row) are not an item -- keep "
        "them out of the ranking.\n"
        "   ANSWER FROM ROWS: when no stored query (even reshaped) computes a part but a "
        "stored query returns the rows that contain its answer (a short series, a few items), "
        "select it with \"listing\": true and the answer is read from its rows. At most 2 "
        "such listing calls per question; keep each one narrow (fixed qualifiers, just the "
        "periods and items asked about). A total is not read from rows: see TOTALS.\n"
        "   TOTAL ROWS: a table's structure may list total_rows (a column value whose rows "
        "already hold the total of the other rows of their group). The program keeps them "
        "from being counted twice: a query that does not use that column reads the total row "
        "of each group that has one (the other rows where a group has none); a query that "
        "selects, groups, counts or orders by it reads only the other rows (the parts). Leave "
        "an optional param on that column out to get the total; fill it to get one part. A "
        "PUBLISHED TOTAL is the answer to a total over that population (a world, all or "
        "overall figure): read it -- the total row itself, e.g. that column's param filled "
        "with the total value -- instead of adding up the parts, which can differ from it "
        "(rounding, members the table does not list): a table's total_rows entry names the "
        "queries that read it (read_with), and a query marked excludes_published_total is a "
        "sum of the parts, not the total. Report both when the question asks for a share of "
        "the total.\n"
        "   LISTS: a question that asks to list, show or compare MANY items (every item of "
        "a kind, all entities, a full table for some periods) is ONE call -- a query that "
        "filters only by what the items share (period, qualifiers) and returns one row per "
        "item and period -- marked \"listing\": true; never one call per item. A measure "
        "with its optional entity/item params left out is exactly such a query. Select only "
        "the columns the answer needs and fix each qualifier to one value, so the rows "
        "stay short. A listing returns up to a few thousand rows.\n"
        "   CATEGORY QUESTIONS: a question about a kind of thing in general (a measure "
        "across all the entities or items of a table) that names no specific "
        "items covers EVERY item the table holds -- answer it with one listing query over "
        "all items, never with a sample of items you choose.\n"
        "   RELATIVE PERIODS ('past N years', 'recent', 'latest', 'this year') count back "
        "from the LATEST period the table holds (a period column's \"periods\" gives the "
        "earliest..latest value per granularity), not from "
        "your own knowledge of the date; complete periods first (a partial current year "
        f"only when the question asks for it). Today is {today}.\n"
        "3. NO MATCH: when no stored query of these tables answers a part of the question -- "
        "not with a list of values, a reshape, or by reading its answer from listed rows -- "
        "and no query form can (rule 5), "
        "do not approximate it with a query that answers something else -- list that part "
        "in no_match with the reason (which catalog ids you considered and why none fits). "
        "A stored query whose filters and params cover the part DOES answer it: fill its "
        "params instead. Do not give up on a stored query because of one of its fixed "
        "conditions before the preview has measured it.\n"
        "4. Each call answers ONE part with ONE stored query of the table you name: "
        "{\"table\", \"query_id\", \"params\"} (plus \"listing\" when it is a listing, and "
        "\"reshape\" when you reshape its result). The "
        "query_id must belong to that table. Use only the parameter names the query "
        "declares; give every parameter not marked optional a value of its type.\n"
        "5. QUERY FORM (last resort): when no stored query answers a part -- not reshaped, "
        "listed, chained or with a list of values -- fill a form instead of a query_id: "
        "{\"table\": \"<one candidate table>\", \"form\": {\"select\": [\"<column>\" | "
        "{\"agg\": \"sum|avg|min|max|count|count_distinct\", \"column\": \"<column>\" (omit "
        "for count of rows), \"as\": \"<name>\"}], \"where\": [{\"column\": \"<column>\", "
        "\"op\": \"= != < <= > >= between in not_in contains ilike is_null not_null\", "
        "\"value\": <value, a list for in/not_in/between>}], \"group_by\": [\"<column>\"], "
        "\"order_by\": [{\"column\": \"<column or an \"as\" name>\", \"dir\": "
        "\"asc|desc\"}], \"limit\": n, \"distinct\": false}}. A column may be "
        "{\"column\": \"<date column>\", \"fn\": \"year|month|quarter\"}. Only columns of "
        "that table; no joins. Values follow the same rules as parameters (valid values, "
        "never guessed identifiers); a where value may also be {\"param\": \"<name>\"} with "
        "that name in params (e.g. filled from_call). The program applies the table's "
        "total-row rule to a form too (a published total is never added to its parts). At "
        "most 2 form calls; a form's result is reported as not verified, so prefer any stored "
        "query that fits.\n\n"
        "Return JSON only."
    )
    # Layout for prompt caching: everything that is the same across questions
    # (system, candidate tables, inventory, reply format) comes FIRST, the
    # question-specific parts LAST. JSON is compact (no indentation).
    def _j(x) -> str:
        return json.dumps(x, ensure_ascii=False, separators=(",", ":"))

    fail_block = ""
    if failures:
        fail_block = ("\n\nPREVIOUS ATTEMPT FAILED. Fix ONLY what is shown to be wrong: a "
                      "refused selection (choose a stored query that exists in the named table), "
                      "a parameter value that is invalid or absent from its column (take the "
                      "valid one from allowed_values / valid_combinations / existing_similar), "
                      "an identifier listed in unsupported_identifiers (never use it again), or "
                      "a value another call must find first (chain the calls). Keep every value "
                      "listed under keep -- the entity, period and qualifiers the question asks "
                      "for -- unchanged, and never leave one out to get rows: a stored query "
                      "that runs and returns no rows is a valid answer. Each retry call must name "
                      "the failed call it replaces in \"retry_of\" (its number in the failures "
                      "list, from 1). If no stored query can answer the part, report it in "
                      "no_match instead.\n" + _j(failures))
    preview_block = ""
    if preview:
        preview_block = ("\n\nPREVIEW OF YOUR PROPOSED CALLS (measured by the program; this reply is "
                         "FINAL -- the calls you return now are run for the answer). Keep a call whose "
                         "preview shows it reads the population the part asks about; replace one whose "
                         "rows_selected is 0 because a value is wrong, whose error names a fix, or "
                         "where a condition leaves out rows the part needs (then pick a query without "
                         "it, or fill a form). A condition that leaves out 0 rows does not change the "
                         "result: keep that query. Rows shown here are already results you may use in "
                         "later calls. Return the full list of final calls (repeat a call to keep it) "
                         "and no_match only for parts nothing can answer:\n" + _j(preview))
    inv_block = ("\n\nALL TABLES (every loaded table; describe any of them):\n"
                 + _j(inventory)) if inventory else ""
    doc_block = ""
    if doc_context:
        doc_block = ("\n\nDOCUMENT EVIDENCE (retrieved from the documents for this question; a "
                     "value stated here may fill a parameter -- the table answers the question, "
                     "these only supply values):\n"
                     + "\n".join(f"[{d.get('id') or i + 1}] {d.get('text') or ''}"
                                 for i, d in enumerate(doc_context)))
    rel_block = ("\n\nRELEVANCE (candidate tables, most relevant first):\n" + _j(relevance)
                 if relevance else "")
    user = ("CANDIDATE TABLES:\n" + _j(catalogs) + inv_block + "\n\n"
            'Return JSON: {"needed": true|false, "reason": "...", "describe": ["<table>"], '
            '"calls": [{"table": "...", '
            '"query_id": "<catalog id>", "params": {"name": value | {"from_call": 1, "column": "..."}}, '
            '"listing": false, "reshape": null, "scope": null, "retry_of": null}'
            ' | {"table": "...", "form": {...}, "params": {}}], '
            '"no_match": [{"part": "<part of the question>", "reason": "..."}]}'
            + rel_block + doc_block + preview_block + fail_block + f"\n\nQUESTION: {question}")
    return system, user

PROMPTS = {
    "table_profile": table_profile,
    "table_profile_columns": table_profile_columns,
    "table_profile_synthesis": table_profile_synthesis,
    "table_profile_capabilities": table_profile_capabilities,
    "table_refine": table_refine,
    "table_measure_repair": table_measure_repair,
    "table_concept_map": table_concept_map,
    "table_sql_repair": table_sql_repair,
    "table_verify_columns": table_verify_columns,
    "table_verify_items": table_verify_items,
    "table_lookups": table_lookups,
    "table_query_select": table_query_select,
    "chunk_classification": chunk_classification,
    "class_proposal": class_identification_and_expansion,
    "match_dedup": match_dedup,
    "concept_grouping": concept_grouping,
    "compact_description": compact_description,
    "document_summarize": document_summarize,
    "classification_audit": classification_audit,
    "artifact_chunk_extract": artifact_chunk_extract,
    "artifact_chunk_extract_with_entities": artifact_chunk_extract_with_entities,
    "artifact_document_summary": artifact_document_summary,
    # Evaluated (near-lossless) document summarizer
    "evaluated_summary_chunk": evaluated_summary_chunk,
    "summary_question_gen": summary_question_gen,
    "summary_evaluate": summary_evaluate,
    "summary_revise": summary_revise,
    "document_subject": document_subject,
    "entity_extract": entity_extract,
    "entity_validate": entity_validate,
    "concept_extract": concept_extract,
    "relationship_extract": relationship_extract,
    "relationship_verify": relationship_verify,
    "relationship_orphan_check": relationship_orphan_check,
    "relationship_repair": relationship_repair,
    # Phase 2a — table extraction (vision)
    "table_extract_vision": table_extract_vision,
    "table_extract_page_vision": table_extract_page_vision,
    # Phase 2a follow-up — table → KG anchor-bucket grouping
    "table_concept_grouping": table_concept_grouping,
    # Milestone F
    # NOTE: dispatched through the `document_summarize` TASK (see
    # db_document_ingest._compress_summary_for_embed) -- PROMPTS keys and
    # router task names are independent lookups, and reusing the task
    # avoids adding an entry to every models.yaml preset on a live deploy.
    "embed_digest": embed_digest,
    # Corpus selection — dispatched through `document_summarize` for the same
    # reason as embed_digest above (no models.yaml preset entry needed).
    "document_type_label": document_type_label,
    "document_type_consolidate": document_type_consolidate,
    "question_parse": question_parse,
    "question_relations": question_relations,
    "geographic_containment": geographic_containment,
    "concept_expansion": concept_expansion,
    "query_decompose": query_decompose,
    "entity_probes": entity_probes,
    "retrieval_rounds_plan": retrieval_rounds_plan,
    "chunk_relevance_filter": chunk_relevance_filter,
    "answer_simple_qa": answer_simple_qa,
    "answer_listing_analysis": answer_listing_analysis,
    "answer_deep_research": answer_deep_research,
    # Milestone G
    "follow_up_resolution": follow_up_resolution,
    "answer_conversation_turn": answer_conversation_turn,
    # Insight + Recommendation generation
    "insight_gen": insight_gen,
    "recommendation_gen": recommendation_gen,
    # Artifact rollup (hierarchical clustered merge) + lossless eval/revise loop
    "artifact_merge": artifact_merge,
    "artifact_merge_evaluate": artifact_merge_evaluate,
    "artifact_merge_revise": artifact_merge_revise,
    # Eval framework (LLM-as-judge)
    "judge_comprehensiveness": judge_comprehensiveness,
    "judge_no_hallucination": judge_no_hallucination,
    "judge_gap_detection": judge_gap_detection,
    "judge_consistency": judge_consistency,
}


def alias_judge(pairs: list[dict[str, str]]) -> tuple[str, str]:
    """Keep or drop corpus-mined synonym pairs (task `alias_judge`).

    The miner reads "NAME (other name)" and "X, also known as Y" off the
    text. In FDA labels that is a fixed brand/generic convention, but in
    scraped web text the bracket as often names an owner, a place or a note:
    on the 2026-10-19 web-search build ~440 of 614 judged pairs were false
    (`Germu\\nRefinery (PetroChina)` -> Refinery <-> PetroChina, `Department
    of Energy (DoE)` -> Energy <-> DoE, `China (PepsiCo Foods)`).

    `pairs`: [{"id", "a", "b", "context"}] -- context is the passage the
    pair was mined from. Returns JSON {"same": [ids], "different": [ids]};
    an id in neither list counts as unjudged and is asked again next run.
    Ids only, no reasons: one verdict costs ~3 output tokens.
    """
    system = (
        "You audit a synonym table that a search engine uses to rewrite "
        "queries: a question that mentions A will also search for B, and the "
        "answer model is told A and B are the same thing. Each pair was "
        "mined automatically from the passage shown, usually from a "
        "parenthesis such as \"NAME (other name)\", and many are wrong.\n\n"
        "Answer SAME only when A and B are two names for ONE real-world "
        "thing, so the swap is safe in ANY question:\n"
        "  - an acronym and its full expansion (WHO / World Health "
        "Organization, SEC / Securities and Exchange Commission);\n"
        "  - a brand and its generic or active ingredient (Mounjaro / "
        "tirzepatide);\n"
        "  - a short and a legal name of the same organisation (Aramco / "
        "Saudi Aramco), a former and a current name, a spelling, "
        "translation or transliteration variant.\n\n"
        "Answer DIFFERENT for everything else, including:\n"
        "  - a facility, product, brand line or subsidiary vs its owner, "
        "operator or parent (Germu Refinery / PetroChina);\n"
        "  - a place vs something located there, or vice versa (Hanoi / "
        "Quang Minh Industrial Park, China / PepsiCo Foods);\n"
        "  - a category or common noun vs one member (Refinery / Shell, "
        "Deposit / CDs);\n"
        "  - a FRAGMENT of a name vs the acronym of the whole name (Energy / "
        "DoE, where the passage says Department of Energy (DoE); Things / "
        "IIoT) -- judge the two strings exactly as written;\n"
        "  - a person vs a role or title, two different people or "
        "companies, a value or a unit, web-page text (Download PDF, Show "
        "more, Live).\n"
        "When unsure, answer DIFFERENT: a wrong pair corrupts every query "
        "that mentions either name, a missing pair only loses some recall.\n\n"
        "Put every id in exactly one of the two lists. Return ONE JSON "
        "object on ONE line and nothing else."
    )
    lines = "\n".join(
        f'{p["id"]}. A="{p["a"]}" | B="{p["b"]}" | passage: "{p.get("context") or "-"}"'
        for p in pairs
    )
    user = (
        f"PAIRS:\n{lines}\n\n"
        'Return JSON: {"same": [ids], "different": [ids]}'
    )
    return system, user


# --------------------------------------------------------------------------- #
# Standing LLM-as-judge evaluations (backend/app/evals/judge_evals.py).
# Yes/no per item with a one-line reason; nothing is changed in the graph.
# --------------------------------------------------------------------------- #

def eval_typing_judge(items: list[dict[str, Any]]) -> tuple[str, str]:
    """eval-typing: is each entity (or concept) typed with a right class?

    `items`: [{"id", "name", "kind", "class", "class_definition", "parents",
    "passage"}]. Returns JSON {"decisions": [{"id", "verdict": "yes"|"no",
    "reason"}]}.
    """
    system = (
        "You review how a knowledge graph typed the things it extracted from "
        "documents. For each item decide whether its CLASS is right.\n\n"
        "kind=entity: a named thing (company, person, place, product, project, "
        "document, event). yes = '<name> is a <class>' is true, using the class "
        "definition and the passage.\n"
        "kind=concept: a general idea (a measure, condition, process, policy "
        "type, technology). yes = the concept is a kind of <class> or falls "
        "squarely under it.\n\n"
        "no = the class is wrong (a company typed as a Person; revenue typed as "
        "a Condition), the item is not what the class describes, or the name is "
        "garbage (a sentence fragment, a bare number). A broad but correct class "
        "is yes (Samsung SDI as Organization). Judge only the class given; do "
        "not ask for a better one.\n"
        "Answer every id. reason: at most 12 words."
    )
    lines = "\n".join(
        f'{i["id"]}. name: {i["name"]} | kind: {i["kind"]} | class: {i["class"]}'
        f' | class definition: {i["class_definition"] or "(none)"}'
        f' | parents: {i["parents"] or "(none)"}\n   passage: {i["passage"] or "(none)"}'
        for i in items)
    user = (f"ITEMS:\n{lines}\n\n"
            'Return JSON: {"decisions": [{"id": ..., "verdict": "yes"|"no", "reason": "..."}]}')
    return system, user


def eval_definition_judge(items: list[dict[str, Any]]) -> tuple[str, str]:
    """eval-ontology: does each class definition fit its class?

    `items`: [{"id", "class", "definition", "parents"}]. Returns JSON
    {"decisions": [{"id", "verdict": "yes"|"no", "reason"}]}.
    """
    system = (
        "You review the class definitions of an OWL ontology. For each class "
        "decide whether its DEFINITION is right.\n\n"
        "yes = the definition describes what the class label names, is "
        "factually correct, and is consistent with its parent classes.\n"
        "no = it describes something else, is wrong, contradicts its parents "
        "(a 'Revenue' defined as a cost; a subclass of Event defined as an "
        "organisation), only repeats the label ('Battery: a battery'), or is "
        "garbled or cut off.\n"
        "Short or plain definitions are fine. Do not judge whether the class "
        "should exist.\n"
        "Answer every id. reason: at most 12 words."
    )
    lines = "\n".join(
        f'{i["id"]}. class: {i["class"]} | parents: {i["parents"] or "(none)"}'
        f'\n   definition: {i["definition"]}'
        for i in items)
    user = (f"CLASSES:\n{lines}\n\n"
            'Return JSON: {"decisions": [{"id": ..., "verdict": "yes"|"no", "reason": "..."}]}')
    return system, user


def endpoint_class_review(items: list[dict[str, Any]], roots: list[dict[str, str]]) -> tuple[str, str]:
    """prune-expand: review classes created from relation endpoints
    (`endpoint_class_review.py`). Each one was minted because a proposed
    relation named it; its parent was copied from the other end of the
    relation and its definition is a placeholder.

    `items`: [{"id", "class", "parent", "relations"}]; `roots`: [{LABEL,
    DESCRIPTION}]. Returns JSON {"decisions": [{"id", "verdict":
    "keep"|"drop", "parent": "<root label>|CURRENT", "definition"}]}.
    """
    menu = "\n".join(f"- {r['LABEL']}: {r.get('DESCRIPTION') or ''}".rstrip() for r in roots)
    system = (
        "You review new classes of an OWL ontology. Each class was created "
        "because a relation extracted from a document named it.\n\n"
        "For each class decide:\n"
        "verdict: keep = a reusable KIND of thing, measure, event, process or "
        "concept that documents talk about (CostOfSales, MineSite, "
        "TradePayable, BatterySwapping). drop = not a class: an opinion or "
        "slogan (BestForYou, BetterCars), a comparison or change "
        "(LowerPrices, PriceHike), a value, date range or bucket "
        "(LaterThanFiveYears, WithinOneYear), an adjective or state "
        "(Impaired), a verb, or a name glued to arbitrary words.\n"
        "parent (keep only): the ONE label from ROOTS that the class is a "
        "kind of, or CURRENT when its current parent is already right and "
        "more specific. A financial amount or ratio is a quantity, never an "
        "agent or organisation; a site or facility is not a debt.\n"
        "definition (keep only): one plain sentence saying what the class is, "
        "in general terms, not about one document. Do not repeat the label "
        "as the whole definition.\n"
        "Answer every id."
    )
    lines = "\n".join(
        f'{i["id"]}. class: {i["class"]} | current parent: {i["parent"] or "(none)"}'
        f'\n   relations: {i["relations"] or "(none)"}'
        for i in items)
    user = (f"ROOTS:\n{menu}\n\nCLASSES:\n{lines}\n\n"
            'Return JSON: {"decisions": [{"id": ..., "verdict": "keep"|"drop", '
            '"parent": "<ROOT label or CURRENT>", "definition": "..."}]}')
    return system, user


def _source_relation_lines(pairs: list[dict]) -> str:
    def side(x: dict) -> str:
        parents = ", ".join(x.get("parents") or []) or "none"
        also = f'; also called: {", ".join(x["also"])}' if x.get("also") else ""
        return (f'"{x["label"]}" [from {x.get("source", "?")}; parents: {parents}{also}] '
                f'{(x.get("desc") or "")[:220]}')
    return "\n".join(f'{p["id"]}. A={side(p["a"])}\n   B={side(p["b"])}' for p in pairs)


def source_class_relation_judge(pairs: list[dict]) -> tuple[str, str]:
    """Relate pairs of EXISTING classes from different source ontologies.

    `pairs`: [{"id", "a": {label, iri, desc, parents, source}, "b": {...}}].
    Returns JSON {"decisions": [{"id", "relation", "common_parent", "reason"}]} with relation in
    equivalent | a_subclass_of_b | b_subclass_of_a | siblings | related | unrelated.
    The rule is general: no example or term of any one domain belongs in it.
    """
    system = (
        "You compare pairs of ontology classes and decide how the two concepts "
        "relate. Judge by meaning (definition, then parents), not by the name "
        "alone: the same word can name different things, and different words the "
        "same thing. Return ONE JSON object and nothing else.\n\n"
        "Ask these questions in order and stop at the first yes:\n"
        "1. Is every possible A also a B, AND every possible B also an A? -> "
        "equivalent. Test both directions: look for one thing that is an A but "
        "not a B, then for one that is a B but not an A. If you can name either, "
        "it is not equivalent.\n"
        "2. Is every possible A a B, while some B is not an A? -> a_subclass_of_b "
        "(A is a kind of B).\n"
        "3. Is every possible B an A, while some A is not a B? -> b_subclass_of_a "
        "(B is a kind of A).\n"
        "4. Are A and B two different kinds of one more general concept that is "
        "specific enough to define both? -> siblings; name that concept in "
        "common_parent. A concept as wide as thing, object, amount or activity "
        "does not count.\n"
        "5. Are they connected in another way? -> related: used, listed or "
        "reported together; a part and its whole; a cause and its effect; an "
        "activity and its result; a thing and a record, measure or property of "
        "it; two sides of one exchange.\n"
        "6. Otherwise -> unrelated.\n\n"
        "Rules:\n"
        "- 'A kind of' is not 'a part of', 'included in' or 'counted with'. A "
        "definition that lists A beside B ('A and B') makes neither a kind of "
        "the other.\n"
        "- When one definition covers more cases than the other, they are not "
        "equivalent, even if people use the names loosely for each other.\n"
        "- 'Also called' lists other names the ontology gives that same class: "
        "they show what it covers, together with its definition.\n"
        "- When a definition is missing, use the name and parents, and be "
        "stricter: answer equivalent only when the names can mean one thing.\n"
        "- When unsure between equivalent and anything else, do NOT answer "
        "equivalent: a wrong equivalence merges two concepts for every "
        "downstream user, a missed one only leaves two classes. When unsure "
        "between a kind of and related, answer related.\n\n"
        "For each pair return id (as given), relation, common_parent (siblings "
        "only, else null) and reason (at most 20 words; when it is not "
        "equivalent, the case that tells them apart). Write the JSON on ONE line."
    )
    user = (
        f"PAIRS:\n{_source_relation_lines(pairs)}\n\n"
        'Return JSON: {"decisions": [{"id": ..., "relation": ..., "common_parent": ..., "reason": ...}]}'
    )
    return system, user
