# python

The Python side of the pipeline (`model_maker`), run by the `model-maker` command at the
repository's root:

| Module | What it does |
|---|---|
| `words` | how a prompt is read: what kind of 3-D object, which checks apply, its usual size, the picture's words |
| `painter`, `cutout`, `picture_checks` | the picture tries (FLUX.1 [schnell]), the cut-out (BiRefNet), the picture checks |
| `shape_net`, `shape_vae`, `simplify` | the shape (TripoSG's weights with our own denoiser and decoder), brought to its triangle budget |
| `paint` | six views painted to fit the shape (MV-Adapter), back onto it |
| `object_checks`, `weapon_checks`, `inspection` | the measured checks |
| `carving` | a web the shape model put in a hole the picture shows (a jug's handle) cut away by the picture's silhouette |
| `render`, `bake`, `glb`, `report` | our rasteriser, the texture bake, the `.glb` with its marks, the report page |
| `two_pictures`, `picture_editor` | an animal's front picture and what is made of both (`make --two-pictures`), the picture editor's process |
| `animal_face`, `clean_pictures` | the nose and the eyes found in both pictures, the clean pictures the later steps use |
| `hair_lines`, `picture_whiskers`, `whisker_joining`, `brow_hairs`, `dark_hairs`, `side_hairs` | the whiskers in a head picture found, removed and joined to whole hairs |
| `animal_head`, `shape_fixes` | the made head measured, its small faults put right |
| `head_pass`, `paint_join` | the chest and the head painted again from the front picture, the views joined |
| `whiskers`, `grown_whiskers` | whiskers on the mesh, from the table or as the front picture showed them |
| `pipeline` | the stages and each object's folder |
| `registry` | the models' licences and file sums, checked before loading |
| `device` | where the models run (an NVIDIA card, Apple's Metal, an Intel card or the processor) and each model's float type there; the one place that names a backend |
| `processes`, `parent` | programs started and stopped on each system (the question judge's server), and the pipeline tied to the program that started it |

`tests/` holds the tests of everything that runs without a card:
`cd python && python -m unittest discover -s tests -t .`
