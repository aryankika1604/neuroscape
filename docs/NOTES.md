# Presenter notes

Plain-language notes for each step of the tower work. Use them when presenting.
Every number below comes from running the real model; none is made up.

## Phase 0 – Baseline

- We saved the whole working project as one commit before changing anything.
- If something breaks later, we can always go back to this point.

## Phase 1 – The data behind the tower

- The model reads a sentence in 28 steps. We call each step a floor. Floor 0 is the raw words.
- For every word on every floor we now record how much its meaning-vector **turned** since the floor below.
- We show that turn as an angle. 0° means "did not change". 90° means "completely different direction".
- What the real numbers look like: the first step (floor 0 to 1) turns every word by about 80–90°. After that a normal step is about 20°, and the biggest is about 50°.
- Because we use an angle, one simple scale (0° to about 91°) shows both the big first step and the small later ones. Nothing is cut off or stretched.
- The very first word of a sentence behaves oddly in this model: it changes a lot on floors 1–3 and then almost freezes (under 1° per floor) from floor 4 to 26. We draw it as it is, but we do not let it set the scale, and the legend says so.
- Attention is "which earlier words a word looks at". The model has 16 attention heads per floor. By default we show their **average**, and say that it is an average.
- An honest surprise: from floor 4 up, most of that average attention (roughly half to nine tenths) goes to the first word. We show this as it is.
- Each example now has a short story: at most 4 captions of at most 12 words. Every caption is checked by code against the model, so a caption cannot say something the model did not do.
- Example of a messy but true caption: on floor 18 the model briefly guesses "are" after "The dog near the trees", then corrects itself to "is" by floor 25.
