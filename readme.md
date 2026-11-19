# ASTRAPÉ

This is ASTRAPÉ. It initialises a number of electrons in an ambient atmosphere and electric field and simulates their flight and collisions as well as space charge effects.

Requires an AMReX installation.

To run the code: 

```bash
./driver.sh
```
By default this will choose the experiment test-case called "dry-air", which is detailed in `configs/dry-air.toml`. By creating a new `config.toml` and passing its name to `driver.sh`, e.g. `my-exp.toml`, then

```bash
./driver.sh --experiment my-exp
```

To run the post-processing plots, call 

```bash
./scripts/post.sh -h
```
for an overview of options. 

For documentation, [see the Wiki.](https://gitlab.gbar.dtu.dk/chrstk/astrape/-/wikis/home)

![Image](media/example.png)

---

 
:boom: :boom: :boom: 
