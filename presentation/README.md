# 20-minute class presentation

Source of the slide deck: the files it is rendered from, kept here so they
survive and can be versioned.

    project/deck.json          index: order, sections, typefaces
    project/deck.css           shared styles for every slide
    project/slides/<id>.html   one file per slide, in `order`

21 slides, roughly one minute each. Speaker notes are in the `<aside>` of each
slide file and are what you would actually say; they are written to be spoken,
not read off the screen.

Structure, by section:

1. `cover` - `pseudodemos`   the problem, the paper's contribution, the architecture
                             (`graph` is the diagram of sigma/phi/psi and their relations)
2. `divider-ext` - `ext-b`   our two extensions
3. `design` - `setup`        experimental design and the paired protocol
4. `res-val` - `res-sim`     the two results that contradict each other
5. `divider-contradiction` - `diagnosis`  ablation and attention, then `context-bit`:
                             why the context pathway could not have worked
6. `limits` - `future`       limitations, one retraction, proposed work

Three slides carry inline SVG diagrams: `graph`, `res-val` and `attention`. The same
markup is kept standalone, with PNG exports, in `../figures/`.

The deck exports to PDF or PowerPoint. Typefaces
are Space Grotesk (headings) and Inter (body), both Google Fonts, both of which
travel into the exported file.
