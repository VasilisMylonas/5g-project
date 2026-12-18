// Παράγεται από report/make_tables.py, μην το επεξεργαστείτε.
#let lstm-variants-table = table(columns: (auto,auto,auto,auto,auto,auto,auto),
  table.hline(stroke: 0.7pt),
  [], table.cell(colspan: 2)[Internet], table.cell(colspan: 2)[SMS], table.cell(colspan: 2)[Calls],
  table.hline(stroke: 0.4pt),
  [], [$h=1$], [$H=5$], [$h=1$], [$H=5$], [$h=1$], [$H=5$],
  table.hline(stroke: 0.7pt),
  [w = 10, raw], [0,283 ± 0,014 (5)], [0,408 ± 0,005 (5)], [0,561 ± 0,003 (5)], [0,723 ± 0,007 (5)], [0,398 ± 0,004 (5)], [0,517 ± 0,011 (5)],
  [w = 10, deseason], [0,369 ± 0,004 (5)], [0,511 ± 0,012 (5)], [0,600 ± 0,007 (5)], [0,736 ± 0,016 (5)], [0,442 ± 0,005 (5)], [0,548 ± 0,011 (5)],
  table.hline(stroke: 0.4pt),
  [w = 144, raw], [–], [0,452 ± 0,000 (1)], [–], [–], [–], [–],
  [w = 144, deseason], [–], [–], [–], [–], [–], [–],
  table.hline(stroke: 0.7pt),
)
