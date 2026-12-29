# Habitat artwork

The still environment in [pond.webp](pond.webp) was generated with the built-in ImageGen tool and encoded as WebP. The swimmer, biter, fruit, firefly, wakes and contact effects are separately drawn with [Canvas](pond-art.js). The swimmer’s motion comes from [the simulation](pond-world.js). The small illustrations on the experiment links are decorative.

## Environment prompt

> Use case: stylized-concept
> Asset type: one painted, edge-to-edge landscape background for a top-down interactive artificial life simulation. Landscape 3:2, horizontal.
> Primary request: looking straight down into a gorgeous little woodland pond. The composition is 90% unoccupied clear open water, deep rich petrol turquoise to peacock teal, dark enough to see a pale creature swimming in it later. Verdant water lily pads, slim blades of river grasses, a few smooth rounded stones and maidenhair leaves intrude a little ONLY at the extreme corners and very thin strips along the border, asymmetrically framing the open water. The water runs right off the image at every edge. A few lily pads catch warm sunlight and little dew beads. The center and most of the edges must be free of objects.
> Style: a masterfully art directed, whimsical hand-painted nature book illustration with richly layered shapes, soft gouache, nuanced reflected light and lovely visible paint texture. Crisp elegant stylized silhouettes. Through patches of clear luminous water one can just discern dark subtle ghostly submerged leaves and out-of-focus rounded pebbles in the depth. Soft dappled afternoon sunlight from an overhead forest canopy and very faint broken water caustics. Keep the water surface calm, balanced and uncluttered with a generous dark open play area. A gentle sense of magic. The empty water is the subject.
> Constraints: absolutely no characters, animals, flowers, fruit, insects, creatures, landmarks, paths, buildings, bright points in center, ripple circles, lines, writing, text, lettering, UI, dots, symbols, panels, or borders. No visible horizon, no perspective, no pond outline, no white margin.

## Type

The Latin variable font files were bundled locally from Fontsource. DM Sans version 6.0.1 and Fraunces version 6.0.2 are the package versions. Both typefaces are distributed under the SIL Open Font License. The [DM Sans license](type/dm-sans-OFL.txt) and [Fraunces license](type/fraunces-OFL.txt) accompany the files.

## Forest floor

The detour experiment uses [moss.webp](moss.webp), a still background made with the built-in ImageGen tool and encoded as WebP. The beetle, berry, feelers, wooden barriers and movement traces are drawn separately. Only the geometry supplied to the simulation can block a step. The leaves and shadows are scenery.

### Environment prompt

> Use case: stylized-concept
> Asset type: a single landscape 3:2 hand-painted habitat background for a top-down interactive natural history exhibit about a tiny beetle.
> Primary request: Look straight down from above onto a patch of deep moss, like being a small insect on the ground under a tree. Edge to edge artwork. The large central area is empty continuous fine, velvety, lush very dark teal-green forest floor moss. Small strokes, delicate texture. At the extreme outer corners only, a few beautifully rendered miniature ferns and forest sorrel leaves with a few shining drops of dew, dark bark crumbs and ochre brown dry oak leaf tips. Quiet, real, asymmetric. A little hazy, translucent warm light filtering through the canopy, subtle dappled leaf shadows. The center must be a uniform, dark, low-contrast, even surface for a moving light-colored insect and wooden barriers to appear on later. Center is 87% of the image.
> Style: art-directed contemporary children's nature book illustration, beautifully observed whimsical gouache, tactile painted foliage, graceful silhouettes, rich deep spruce green and muted petrol teal moss, a little fresh yellow-green at the very edge. Natural grain. No vignette frame.
> Constraints: completely top-down flat ground level, no horizon. No insects, no animals, no people, no fruit, no berries, no flowers, no mushrooms, no logs, no branches, no stones, no paths, no holes, no bare earth, no water or pond, no text, icons or graphics. No decorative elements in the broad center.

## Illustrated walkthroughs

[The renderer](../tools/render_guide.py) reads simulation data and draws diagrams and animations for the repository. Run `python -m tools.render_guide --movie --flock --forest --warning` from the root with Playwright, Chrome and FFmpeg available. The command updates the figures in `results/guide/` and the cover in `docs/forest.jpg`. To preview them elsewhere, add `--out runs/figures`. Each capture starts at the top of the page so adding a figure earlier in the guide cannot move the others by a fraction of a pixel. The cover shows step 50 of Bean’s ordinary trip on clearing 19. The paired animation shows the two animals on the same ground with the top log extended. Both views pull back together as Bean walks away from the food.

The README, guides and reports use a second layout for screens up to 680 pixels wide. On the project page, GitHub adds a sidebar at 768 pixels and the reading column narrows again. The README switches back to the vertical diagrams from 768 through 940 pixels. [The layout script](../tools/narrow-guide.js) and [stylesheet](../tools/narrow-guide.css) rearrange the same drawings, numbers and neural connections into a vertical sequence. The renderer saves the phone versions in `results/guide/narrow/`. Run `python -m tools.render_guide` to regenerate both sizes of the diagrams without encoding any animations. For the body editor and probability bars, the renderer captures the [interactive page](build.html?step=4) at both desktop and phone widths. The [downloadable kit](creature-kit.zip) includes both sizes of the figures in its guides.

Each animation uses a single side-by-side layout so the two lives stay in view together. The labels beneath each scene leave the top right corner free for GitHub’s play and pause controls. [Pip’s second attack](../results/guide/one-bite.gif) compares two copies from pond 87. The [flock](../results/guide/flock.gif) starts two groups in the same positions and hides neighboring swimmers from one group.

[The interactive diagram](anatomy.html) uses the recorded poses, choices and readings in [anatomy.json](anatomy.json). Run `python -m examples.anatomy --out docs/anatomy.json` in a full checkout to regenerate it. [The drawing code](anatomy-art.js) reuses the beetle and feeder artwork and draws the hopper and its pads. Lines, arrows, labels and interpolated motion illustrate one transition. The hopper world has discrete places and no physical jump trajectory. The step diagram in the README reads the same file.

The [training diagram](../results/guide/swim.png) uses the real contact prediction and survival curves from Pip’s training. The [regulator diagram](../results/guide/endocrine.png) draws two starts, the first update of signal 4 and the positions of the animals at the charge from [the swimmer simulation](second-chances.js). The swimmer uses network 197017 in pond 87, with the extra wait before the first bite. In the second trial the renderer asks the simulation to restore the fourth value once at release. The numbers and subsequent movement come from the two trials. The arrows and labels are explanatory. Run `python -m tools.render_guide` for these diagrams.

[The eye diagram](../results/guide/sight.png) and [the pond’s live eye view](vivarium.html?eye=4) share the [same renderer](sight-art.js). Colored lines mark sampled directions and the gold arrow shows the requested direction before turning limits. We shorten the arrow near Moss to keep both swimmers visible. The numbers come from the [decision inspection](pond-sight.js). Only the observer can see the names and the identity of the surface at the end of each line.

[The paired chase](../results/guide/warning.gif) shows pond 46135, first with Moss 22.5° to one side of the approaching biter, then 67.5°. The [same code](two-swimmers.js) as the browser study calculates every path. Each copy pauses at its own outcome. The [software map](../results/guide/code-map.png) traces the files behind two examples and uses the same beetle and swimmer illustrations as the site.

The [birth record](../results/firstborn/dew.png) and [change of bite recipient](../results/firstborn/transfer.png) are captures of the live family view in ponds 87 and 47091. The narrower versions show the very same families with the panels stacked. Run `python tools/check_family.py http://127.0.0.1:8857/ --illustrate` with the local `docs` folder served on port 8857. Both sides of each chase use the same camera bounds, calculated from the positions of the animals in both copies. The red ring marks the animal that was bitten.
