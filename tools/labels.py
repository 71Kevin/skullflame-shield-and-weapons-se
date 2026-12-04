"""Material labels shared by the models, the bake and the texture painter."""
LABEL = {"metal": 0, "bone": 1, "teeth": 2, "socket": 3, "horn": 4, "leather": 5, "gem": 6, "cavity": 7, "iron": 8,
         "steel": 9, "rune": 10, "wood": 11, "eye": 12}
NAMES = {v: k for k, v in LABEL.items()}
# shapes that use the glow shader (emissive); the rest use the environment-mapped lighting shader
GLOW = {"socket", "gem", "cavity", "rune", "eye"}
