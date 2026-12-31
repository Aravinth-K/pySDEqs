(* ::Package:: *)

(* Loader utilities for categorized loop_equations Wolfram exports. *)

ClearAll[
  LoadLoopEquationData,
  loopEquationWolframDirectory,
  loopEquationDataDirectory,
  loopEquationCategoryFile,
  loopEquationLoadCategory,
  loopEquationLoadBenchmark,
  loopEquationCategory,
  loopEquationSupportEquations,
  loopEquationMinimalResolventEquations,
  loopEquationReducedResolventEquations,
  loopEquationReducedCorrelatorEquations,
  loopEquationFinalEquations,
  loopEquationAllEquations,
  loopEquationSupportRows,
  loopEquationMinimalResolventSupport,
  loopEquationReducedResolventSupport,
  loopEquationReducedCorrelatorSupport,
  loopEquationEliminateVariables,
  loopEquationProtectedVariables,
  loopEquationSpectralPolynomial,
  loopEquationSpectralCurveEquation,
  loopEquationCorrelatorRules,
  loopEquationSummary
];

Options[LoadLoopEquationData] = {"Root" -> Automatic};

LoadLoopEquationData[name_String, OptionsPattern[]] :=
  loopEquationLoadBenchmark[name, OptionValue["Root"]];

LoadLoopEquationData[name_String, root_] :=
  loopEquationLoadBenchmark[name, root];

loopEquationWolframDirectory[] := Module[
  {input = Quiet[Check[$InputFileName, ""]]},
  Which[
    StringQ[input] && input =!= "", DirectoryName[input],
    TrueQ[$Notebooks], NotebookDirectory[],
    True, Directory[]
  ]
];

loopEquationDataDirectory[root_: Automatic] := If[
  root === Automatic,
  FileNameJoin[{loopEquationWolframDirectory[], "data"}],
  root
];

loopEquationCategoryFile[category_String, name_String, root_: Automatic] :=
  FileNameJoin[{loopEquationDataDirectory[root], category, name <> ".wl"}];

loopEquationLoadCategory[category_String, name_String, root_: Automatic] := Module[
  {path = loopEquationCategoryFile[category, name, root]},
  If[FileExistsQ[path], Get[path], Missing["FileAbsent", path]]
];

loopEquationLoadBenchmark[name_String, root_: Automatic] := Module[
  {categories, loaded},
  categories = {
    "metadata",
    "equations",
    "correlators",
    "spectral_curves",
    "support",
    "diagnostics"
  };
  loaded = AssociationThread[
    categories,
    loopEquationLoadCategory[#, name, root] & /@ categories
  ];
  Select[loaded, Not[MissingQ[#]] &]
];

loopEquationCategory[data_Association, category_String] := Module[
  {value = Lookup[data, category, <||>]},
  If[AssociationQ[value], value, <||>]
];

loopEquationSupportEquations[data_Association] :=
  Lookup[loopEquationCategory[data, "equations"], "PostSymmetryLoopEquations", {}];

loopEquationMinimalResolventEquations[data_Association] :=
  Lookup[
    loopEquationCategory[data, "equations"],
    "MinimalResolventLoopEquations",
    loopEquationSupportEquations[data]
  ];

loopEquationReducedResolventEquations[data_Association] :=
  Lookup[loopEquationCategory[data, "equations"], "ReducedResolventLoopEquations", {}];

loopEquationReducedCorrelatorEquations[data_Association] :=
  Lookup[loopEquationCategory[data, "equations"], "ReducedCorrelatorLoopEquations", {}];

loopEquationFinalEquations[data_Association] :=
  Lookup[loopEquationCategory[data, "equations"], "FinalSpectralInputEquations", {}];

loopEquationAllEquations[data_Association] :=
  Join[
    loopEquationReducedResolventEquations[data],
    loopEquationReducedCorrelatorEquations[data],
    loopEquationFinalEquations[data]
  ];

loopEquationSupportRows[data_Association] :=
  Lookup[loopEquationCategory[data, "support"], "Rows", {}];

loopEquationMinimalResolventSupport[data_Association] :=
  Lookup[
    loopEquationCategory[loopEquationCategory[data, "support"], "MinimalResolvent"],
    "Rows",
    loopEquationSupportRows[data]
  ];

loopEquationReducedResolventSupport[data_Association] :=
  Lookup[
    loopEquationCategory[loopEquationCategory[data, "support"], "ReducedResolvent"],
    "Rows",
    {}
  ];

loopEquationReducedCorrelatorSupport[data_Association] :=
  Lookup[
    loopEquationCategory[loopEquationCategory[data, "support"], "ReducedCorrelator"],
    "Rows",
    {}
  ];

loopEquationEliminateVariables[data_Association] := Module[
  {metadata = loopEquationCategory[data, "metadata"],
   diagnostics = loopEquationCategory[data, "diagnostics"]},
  Lookup[metadata, "EliminateVariables", Lookup[diagnostics, "EliminateVariables", {}]]
];

loopEquationProtectedVariables[data_Association] := Module[
  {metadata = loopEquationCategory[data, "metadata"],
   diagnostics = loopEquationCategory[data, "diagnostics"]},
  Lookup[metadata, "ProtectedVariables", Lookup[diagnostics, "ProtectedVariables", {}]]
];

loopEquationSpectralPolynomial[data_Association] :=
  Lookup[loopEquationCategory[data, "spectral_curves"], "SpectralPolynomial", Missing["NotAvailable"]];

loopEquationSpectralCurveEquation[data_Association] :=
  Lookup[loopEquationCategory[data, "spectral_curves"], "SpectralCurveEquation", Missing["NotAvailable"]];

loopEquationCorrelatorRules[data_Association] :=
  Lookup[loopEquationCategory[data, "correlators"], "CorrelatorRules", {}];

loopEquationSummary[data_Association] := Module[
  {metadata = loopEquationCategory[data, "metadata"],
   equations = loopEquationCategory[data, "equations"],
   correlators = loopEquationCategory[data, "correlators"],
   spectral = loopEquationCategory[data, "spectral_curves"]},
  <|
    "Model" -> Lookup[metadata, "Model", Missing["NotAvailable"]],
    "Workflow" -> Lookup[metadata, "Workflow", Missing["NotAvailable"]],
    "MinimalResolventEquationCount" -> Length[Lookup[equations, "MinimalResolventLoopEquations", {}]],
    "ReducedResolventEquationCount" -> Length[Lookup[equations, "ReducedResolventLoopEquations", {}]],
    "ReducedCorrelatorEquationCount" -> Length[Lookup[equations, "ReducedCorrelatorLoopEquations", {}]],
    "SupportEquationCount" -> Length[Lookup[equations, "PostSymmetryLoopEquations", {}]],
    "FinalEquationCount" -> Length[Lookup[equations, "FinalSpectralInputEquations", {}]],
    "CorrelatorRuleCount" -> Lookup[correlators, "CorrelatorRuleCount", 0],
    "DegreeOmega" -> Lookup[spectral, "DegreeOmega", Missing["NotComputed"]],
    "DegreeZ" -> Lookup[spectral, "DegreeZ", Missing["NotComputed"]]
  |>
];
