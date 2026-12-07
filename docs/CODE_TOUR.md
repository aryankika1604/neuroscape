# Code tour

A short guide to the code, file by file: what each file does, in what order things happen, and what to know before reading it.
Read it next to the code. Each part below covers one group of files.

## Pipeline: building the concept map data

These four Python files run on our own computer, not in the browser. They turn lists of words and a set of photos into the files in `data/` that the web page loads. The usual order is `fetch_images.py` (once), then `build.py`, then `validate.py`. All three use `common.py`.

Two ideas to know first:

- **A vector for every meaning.** The CLIP model turns a word or a picture into a list of 512 numbers, called an embedding. Things with a similar meaning get similar lists.
- **Similar means "points the same way".** We scale every vector to length 1. Then multiplying two vectors number by number and adding up (the dot product) gives their *cosine similarity*: close to 1 for the same direction, close to 0 for unrelated.

### `pipeline/common.py`: shared helpers

- Holds what more than one script needs: where the folders are, the names of the models, and a few small functions.
- `load_concepts` reads the word lists in `pipeline/concepts/`, one file per category, and skips repeated words.
- `load_clip` loads the model. `clip_text` and `clip_images` turn words and pictures into vectors.
- `clip_text` can put each word into several short sentences and average their vectors. `build.py` uses three ("dog", "a photo of dog", "the concept of dog"). The browser does the same, so both get the same numbers.
- `clip_text_layers` looks inside the model: it returns what the text part of CLIP holds at the start and after each of its 12 layers, not only at the end.
- `l2` scales vectors to length 1. `knn` finds each item's most similar items. `purity` measures how often those neighbours are in the same category. `centre` subtracts the average vector.
- Idea to know first: all CLIP vectors share a large common part. Subtracting the average (`centre`) removes it, and what is left shows the differences between concepts much better.

### `pipeline/fetch_images.py`: finding photos

- Run once, with an internet connection. It searches Wikimedia Commons for free (CC0) photos of about 200 everyday things, such as "dog" or "lighthouse". (Openverse can be chosen as the source instead.)
- The search terms are the block of words `QUERIES` at the top. Only terms that are also in our concept lists are used.
- For each term, in order: search, download the candidates (4 at a time), ask CLIP how well each picture matches "a photo of <term>", keep the best 3.
- A picture is skipped if it matches too weakly, or if it is nearly the same as one already kept for that term.
- Pictures are saved in `pipeline/raw_images/`. The list of kept pictures, with author, licence and source page, is saved in `pipeline/cache/images_selected.json` after every term.
- Idea to know first: a search engine only matches words in file names and descriptions, so some results do not show the thing at all. CLIP looks at the picture itself, so it can pick the ones that really do.

### `pipeline/build.py`: making the data files

- The main script. `main()` at the bottom is a numbered list of steps; read it first, then the function for each step.
- Step 1: turn every concept and every photo into a vector, and centre texts and images separately (their own average is subtracted from each).
- Step 2: for every item, find its 16 most similar items using the full 512 numbers. These are the "true neighbours".
- Step 3: make two 3D layouts. PCA keeps the three directions in which the concepts differ most. UMAP tries to keep similar concepts close together. Both are fitted on the words only; the photos are placed into them afterwards.
- For each layout a "trust" score is computed per point: how many of its true neighbours are still its neighbours in 3D.
- Step 4: make one more layout for each layer inside the text model, going from the last layer down to the first. Each layer's layout starts from the one above it, so the points move smoothly when the slider in the app is dragged.
- Step 5: write everything: the number arrays, one big picture with all photos as small tiles (the atlas), a larger preview of every photo, the credits, and `universe.json` with the labels and settings. It also writes `tools/parity_fixture.json`, a few known vectors used to check that the browser computes the same numbers.
- Idea to know first: 512 numbers cannot be drawn, so they are squeezed into 3. Something is always lost when doing that, which is why we store the true neighbours and the trust scores next to the layouts.
- Second idea: every layout is shifted and scaled to the same size (nine in ten points within 100 units of the middle) and turned to face the same way as the others (`rotation_to_match`). This is what makes switching between layouts a small move and not a jump.
- Running it again on the same computer gives exactly the same files, because every random choice uses a fixed seed.

### `pipeline/validate.py`: checking the data files

- Run after `build.py`. It reads only the files in `data/`, like the web page does, and checks that they fit together.
- `main()` reads the counts from `universe.json` (how many items, how many numbers per vector, how many layers) and then calls one function per group of checks.
- It checks that each file has the right size, that no number is missing or infinite, that vectors have length 1, that layouts have the expected size, and that every photo has a tile, a preview and a credit with a free licence.
- It also picks 50 items at random, finds the most similar item for each from scratch, and compares that with what is stored.
- Each check prints `ok` or `FAIL`. If anything failed, the script ends with an error, so a broken build is noticed.
- Idea to know first: the binary files are just long rows of numbers with no header. `universe.json` is the only place that says how to read them, so the two must always agree.
