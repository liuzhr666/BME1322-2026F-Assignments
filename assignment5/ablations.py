from models import config


def experiments():
    for seed in range(3):
        for model in ("mlp","cnn","vit"):
            yield f"{model}_s{seed}", config(model), seed, 1., "full"
    yield "mlp_wide", config("mlp", wide=True), 0, 1., "full"
    for fraction in (.10,.25,.50):
        for model in ("mlp","cnn","vit"):
            yield f"{model}_p{int(fraction*100)}", config(model), 0, fraction, "full"
    yield "vit_nopos", config("vit", position=False), 0, 1., "full"
    for mask in ("border","center"):
        yield "cnn_"+mask, config("cnn"), 0, 1., mask
