# Final presentation - script

About 12 minutes plus the demo. Each slide: what's on screen, then what you say.
Figures are in `final_project/pipeline/report/`.

---

## Part 1 - Idea and data (Xiaozao)

**Slide 1 - Title**
*On screen: one frame of the zoom at each scale - cell, river, galaxy.*

Hi everyone. We're Hongyu, Ruyi and Xiaozao. What we made is one continuous
zoom - you start inside a cell, you pull out and it becomes a river, you
keep pulling out and it becomes a galaxy. And everything you see on screen
is a small piece cut out of a photo we found. We didn't draw any of it.
The models decided which pieces to use and where to put them.

**Slide 2 - Why cells, rivers and galaxies**
*On screen: a neuron, a river delta, the cosmic web, side by side.*

The theme this semester was "all images are found". So we went looking
through a lot of images, and we noticed something kind of funny: a neuron,
a river delta and the large-scale structure of the universe all look like
the same drawing. There are places where things gather, and there are lines
that connect them. A cell body and its axons. A lake and its channels. A
galaxy cluster and the filaments between clusters. So we decided the thing
we're building is a network - and we're building it out of cells, rivers
and galaxies, which are themselves networks. The material and the result
are the same kind of thing, just at different scales, and we liked that.

**Slide 3 - How it works, in one picture**
*On screen: datasets -> classifier (bias) + three RankNets (taste) -> three worlds.*

The brief asked for two kinds of model. One is a classifier we train
ourselves, used on purpose as a bias. The other is a "chorus" of RankNets,
one for each of us, standing in for our personal taste. In our project
these two do different jobs. The classifier decides where a piece goes -
does it act like a node or like a link. And the taste models decide which
pieces get used in the first place. Since there are three of us, we end up
with three different worlds.

**Slide 4 - The three datasets**
*On screen: three contact sheets.*

We had three sets of images. The first is our building material: about
sixteen hundred photos of cells, rivers and galaxies, which we cut into
small fragments. The second is what we used to teach the classifier: about
five hundred of those images, each one labelled by hand as a node or a
link. And the third is the kind of thing we want to make - real networks,
like neurons, river systems and the cosmic web. We never trained on those.
We only used them at the end to check whether the models make sense.

---

## Part 2 - The models

**Slide 5 - Our bias: is it a node or a link?**
*On screen: a node and a link example from each scale.*

The labels are completely subjective, and that's on purpose. Xiaozao
labelled all of them herself. So if a galaxy is seen edge-on and looks
long and thin, it became a link. If a river widens into something like an
island, it became a node. So the classifier isn't learning what a cell or
a galaxy is. It's learning one person's habit of seeing everything as
either something that gathers or something that connects. That's the bias
we wanted.

**Slide 6 - Does the classifier actually work?**
*On screen: the test results figure.*

We trained it the way we did in class - image features from CLIP, and a
simple classifier on top. The thing we were worried about is that cells,
rivers and galaxies look so different that the model could cheat by just
recognising which kind of picture it is. So we tested it inside each group
separately, and we compared it to a model that only knows the group. On
images it had never seen, it gets it right about nine times out of ten,
and the "cheating" version does a lot worse. So it really is looking at the
shape.

**Slide 7 - What the bias told us about our own material**
*On screen: the network heatmaps, red = link, blue = node.*

When we ran it on real networks, it lights up channels and filaments as
links, which is what we hoped. But the more interesting part was when we
ran it on our own fragments. Almost every cell fragment we had cut came
back as a node - they were all round blobs. Which meant the river had
nothing to be made of. So the classifier sent us back to the photos, and
we cut out two hundred new thin pieces - fibres, axons, little vessels -
and about fifty of those it accepted as links.

**Slide 8 - The chorus: teaching a model our taste**
*On screen: the ranking page (A / about the same / B) and the accuracy chart.*

For the taste models, each of us sat with a page like this and kept
picking which of two images we liked more - a few hundred times for cells,
and around a hundred and twenty times each for galaxies and rivers. Some
questions came back a second time without us knowing, so we could see how
consistent we ourselves are - and honestly, we're not that consistent. The
models end up agreeing with each of us about seventy to eighty-five
percent of the time on pairs they never saw, which is close to as good as
it can get, given how much we disagree with ourselves. The one exception
was Ruyi's galaxies - the model just couldn't pick up what she likes, so
for her galaxy we used her answers directly.

**Slide 9 - We really do have different taste**
*On screen: each person's favourite and least favourite cells, and the three chosen rivers.*

And the tastes really are different. Hongyu likes soft, glowing, round
cells. Xiaozao likes saturated reds and oranges with messy edges. Ruyi
likes simple, smooth shapes. If you take one person's model and ask it to
guess another person's answers, it's barely better than a coin flip. The
rivers were our favourite result. Xiaozao and Hongyu both ended up picking
rivers that branch out into deltas and braided channels - basically rivers
that are already networks. And Ruyi went the opposite way: one single river
winding through a forest. Her model and ours disagree almost completely.

---

## Part 3 - Putting it together (visualization)

**Slide 10 - How a world gets built**
*On screen: the flow from 520 fragments to 144 in one world.*

So here's how one world gets built. We start with about five hundred
fragments. The classifier labels each one as a node or a link. Then my
taste model picks my favourites - the best nodes and the best links. Nodes
grow into the cell tissue and the hubs of the network, and links get laid
along the river. We only fixed one thing by hand: we always keep some links,
so there's enough material for the river. The galaxy I like most becomes
the star field, and the river I like most becomes the shape of the river.
And every single piece remembers why it's there - you can click on it.

**Slide 11 - Demo**
*Live: Xiaozao's world - zoom cell, river, galaxy - press v - click a piece -
switch to Hongyu's - switch to Ruyi's. Keep a screen recording as backup.*

Let me just show you. This is Xiaozao's world... [zoom through]. If I press
V, you can see what the classifier thinks - orange is node, blue is link.
If I click on a piece, it tells you why it's here. Now let's switch to
Hongyu's world... and Ruyi's. Same rules, same pile of fragments - but they
only share about half of their pieces.

**Slide 12 - Two ways we could organise it**
*On screen: two small sketches - one big mixed network vs three layers.*

There's one question we're still going back and forth on. One option is to
throw everything into one big network - cells, rivers and galaxies all
mixed - and only let the classifier decide where things sit. Then scale
kind of disappears, and only node and link are left. The other option,
which is closer to what you just saw, is three layers, each with its own
taste model, and the pieces rearrange as you zoom from one layer to the
next. We'd honestly love to hear what you think is the better answer.

**Slide 13 - What didn't quite work**
*On screen: short list.*

A few honest limits. The bias is one person's labels - that's the idea,
but it's narrow. We didn't have that much ranking data, and we're not very
consistent ourselves. The thin pieces were cut after we ranked, so the
models are guessing our taste on those. And the river part of the zoom is
still pretty heavy to run.

**Slide 14 - Thanks**
*On screen: the three worlds as thumbnails.*

That's it - thank you. Happy to take questions.

---

## Notes for whoever presents the visualization

- Where it fits: this is the "models assemble new forms" part of the brief.
  Everything before produces two numbers for each piece - how much it looks
  like a link, and how much each of us likes it. The visualization is where
  those two numbers turn into a position on screen.
- If asked "why does the classifier decide position and not choice": a bias
  should shape how things are arranged, not just filter them.
- If asked "why the same rules for all three worlds": so any difference you
  see comes from the models, not from us.
- River layer data: `river_package.zip` - each person's chosen river, plus a
  grid of node/link values over that photo (islands and bends read as
  nodes, channels as links). README inside.
