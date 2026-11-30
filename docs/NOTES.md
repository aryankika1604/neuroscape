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

## Phase 2 – The tower (structure only)

- The Lab now opens on a **tower**. It is the model's own shape: 29 floors stacked up, floor 0 at the bottom (the words as typed) and floor 28 at the top (the answer).
- Each floor is a see-through plate. On it sits one ball for every word piece of the sentence.
- A thin line joins the same word from floor to floor, so you can follow one word all the way up.
- Where a ball sits means only three plain things: left-to-right is the order of the words, up is the floor, and depth is which sentence. No measurement is hidden in the position.
- The sentence is written along the bottom. When the model splits a word into pieces ("fish" + "erman"), the pieces sit together so it still reads as one word.
- The ruler on the left lists floors 0 to 28 and marks where you are. Click a number to go there.
- Scroll, or press the up and down arrows, to move one floor at a time. The camera glides; it does not jump. Dragging still turns the view, and pinch or Ctrl + scroll zooms.
- "Whole tower" shows everything at once. "Play" rides from the bottom floor to the top.
- Clicking a ball tells the program exactly which word and which floor you clicked. We tested this from far away and from close up.
- At this stage all balls and lines look the same on purpose. The real measurements are added in the next phase.
- The earlier view is still there under "Space view".
