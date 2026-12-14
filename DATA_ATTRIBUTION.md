# Data provenance and attribution

The original five-way SemEval-2013 Task 7 release contains the BEETLE and SciEntsBank student-response corpora. The source archive and its Creative Commons Attribution-ShareAlike 3.0 Unported license are retained in `data/original/`.

Source repository: https://github.com/myrosia/semeval-2013-task7

Pinned revision: `5157c69f914e8c581045c03e98f96398d40a91b8`

Archive SHA-256: `57c14e5c260d8cfd774f3fb954985d94bcfa3407029bfe585179650b907dbf9b`

Task authors: Myroslava Dzikovska, Rodney Nielsen, Chris Brew, Claudia Leacock, Danilo Giampiccolo, Luisa Bentivogli, Peter Clark, Ido Dagan, and Hoa Trang Dang.

Task paper: *SemEval-2013 Task 7: The Joint Student Response Analysis and 8th Recognizing Textual Entailment Challenge* (2013), Proceedings of SemEval 2013, pages 263-274. https://aclanthology.org/S13-2045/

License: https://creativecommons.org/licenses/by-sa/3.0/

## Adaptations in this package

`data/records.csv` parses the release's canonical Core XML records and preserves original labels, question identifiers, answer identifiers, source paths, questions, student answers, and reference answers. It normalizes whitespace and adds a binary outcome (`correct=1`; other labels `0`) and an exact question/answer content hash. `data/predictions.csv`, `data/calibration_predictions.csv`, and `cache/embeddings.npz` are derived representations or model outputs. These adapted data files and the original archive retain CC BY-SA 3.0; the project software is separately MIT licensed.

The source authors and institutions are credited for the benchmark. Their inclusion does not imply endorsement of the new review-allocation method. Original release notices remain in the bundled archive. Counts, duplicate audits, archive fingerprints, and the binary-mapping rule are recorded in the data manifests.
