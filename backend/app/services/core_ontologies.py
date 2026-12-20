"""The ontologies every merge contains, relative to the repository."""
CORE = [
    "source_ontologies/core_ontologies/viao_intelligence_artifact_ontology_v2.owl",
    "source_ontologies/core_ontologies/foaf.rdf",
    "source_ontologies/core_ontologies/org.ttl",
    "source_ontologies/core_ontologies/geography_ontology.owl",
    # Added 2026-09-27. It sat in core_ontologies/ unmerged, and its absence
    # caused three separate downstream failures:
    #   1. enrich-geo rejected `California (Region) in United States (Country)`
    #      -- 44% of its rejections. The base geography ontology has no
    #      sub-national class, so states typed as `Region`, which the
    #      containment level table ranks ABOVE `Country`.
    #   2. a utility 10-K typed California, Iowa, Nevada, Oregon, Utah, Wyoming
    #      and five more US STATES as `City`, because City was on the candidate
    #      menu and its sibling was not (see config.yaml pinned_class_labels).
    #   3. `AdministrativeArea` and `Landform` were listed in
    #      extraction.pinned_class_labels, pinning labels that did not exist --
    #      silent no-ops.
    # Declares: AdministrativeArea, PopulatedPlace, City, Landform, WaterBody,
    # Waterway, GeologicalFormation.
    "source_ontologies/core_ontologies/geography_features_extension.owl",
    "source_ontologies/core_ontologies/time.ttl",
    "source_ontologies/core_ontologies/skos.rdf",
    "source_ontologies/core_ontologies/domain_concepts.owl",
]
