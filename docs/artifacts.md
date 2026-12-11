# Technical artifacts

A **technical artifact** is a technical effect on well profiles that is not biology.
This page names the technical artifacts CytoDxRx is built around.
Each technical artifact is added only when it has a detector, a fit and a validation.
Nothing is implemented yet.
The literature behind the names is in the `references` of [CITATION.cff](https://github.com/WayScience/CytoDxRx/blob/main/CITATION.cff), where each `scope` says what the paper supports.
Tilt, control-column offset, parity, quadrant and local spatial have no published reference there and are CytoDxRx's own names.

## Position effects

A position effect is a function of where a well sits on the plate.

| Technical artifact                                     | What it is                                                                                                                                |
| ------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------- |
| tilt (`tilt`)                                          | a smooth additive map, a row part plus a column part, shared by the plates of an experiment, with its own amplitude for each plate layout |
| control-column offset (`control_column_offset`)        | the control columns of a plate differ from each other                                                                                     |
| control-to-interior offset (`control_interior_offset`) | the control columns differ from the interior of the plate                                                                                 |
| parity (`row_parity`, `column_parity`)                 | an alternating pattern across rows or across columns                                                                                      |
| edge (`edge`)                                          | the outer ring of wells differs, for example from evaporation                                                                             |
| row or column effect (`row_effect`, `column_effect`)   | one row or column is shifted on its own                                                                                                   |
| quadrant (`quadrant`)                                  | the four quadrants of the plate differ                                                                                                    |
| local spatial (`local_spatial`)                        | a smooth patch that is not a row-plus-column map                                                                                          |

## Covariate effects

A covariate effect is driven by a measured quantity.
The first one is the cell count of the well, a proxy for confluence.

## Identifiability

Whether a technical artifact can be separated from biology depends on how treatments are placed.
Each technical artifact gets one of three grades for a given design:

- **by design**: the design separates it, for example control wells in two columns that should be identical.
- **under an assumption**: it can be separated if an assumption holds, for example that compounds are placed independently of position.
  The assumption is stated, and tested where it can be.
- **not identifiable**: the design cannot separate it.
  CytoDxRx says so instead of guessing.

For example, if every compound sits at one position and its replicates share that position, the compound and the position are confounded within a plate layout.
Replicate agreement is then partly agreement in position.

`inspect` grades every position effect for every plate layout.
Most effects compare groups of wells, such as the outer ring against the interior, and the rules are:

- **not identifiable**: fewer than two groups have a well in use (compound or control).
- **by design**: every group in use has a control well. This assumes that all control wells hold the same biology.
- **under an assumption**: some group has only compound wells. This assumes that compounds are placed independently of position.

The control-column offset is by design when controls sit in two or more columns, and not identifiable otherwise.
The control-to-interior offset is by design when controls also sit in a column with compounds, under the assumption that most compounds have no effect when the controls sit only in their own columns, and not identifiable without controls or compounds.
An effect is graded for the experiment by its weakest plate layout.

`inspect` also reports what can break an assumption, instead of changing the grade:

- **Controls that differ.** A platemap column that takes more than one value among the control wells, such as a cell type, means the controls may not hold the same biology.
  Columns that only repeat the position of a well are skipped.
- **Compounds placed in library order.** Within each plate layout, the rank of a compound identifier (in natural order, so `X-9` comes before `X-10`) is correlated with the position of its well, row by row and column by column.
  A correlation far from 0 means compounds that were registered together sit together, so placement may follow what they do.
- **Labels that follow position.** When the compounds have labels, such as a pathway, a permutation test asks whether a label goes with a row or a column (labels are shuffled among the compound wells of each plate layout).

These checks can find evidence against independent placement; they cannot show that placement is independent.

## Fitting several technical artifacts

Some technical artifacts share a basis, for example the column part of a tilt and a control-column offset.
They are tested and fitted in a fixed order, each on the profiles left by the corrections before it, and a correction is applied before the next one only when its test finds the artifact; see [corrections](corrections.md).
The order and the units are fixed by the package, not chosen per run.
