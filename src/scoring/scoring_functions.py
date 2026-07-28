from pathlib import Path

import numpy as np
from transformers import AutoModelForMaskedLM

from scoring.functions.binding import BindingAffinity
from scoring.functions.hemolysis import Hemolysis
from scoring.functions.nonfouling import Nonfouling
from scoring.functions.permeability import Permeability
from scoring.functions.solubility import Solubility
from tokenizer.my_tokenizers import SMILES_SPE_Tokenizer


class ScoringFunctions:
    def __init__(self, score_func_names=None, prot_seqs=None, device=None, base_path=None):
        self.score_func_names = list(score_func_names or [])
        prot_seqs = list(prot_seqs or [])
        base_path = Path(base_path or Path(__file__).resolve().parents[2])

        known_names = {
            "binding_affinity1",
            "binding_affinity2",
            "permeability",
            "nonfouling",
            "solubility",
            "hemolysis",
        }
        unknown_names = set(self.score_func_names) - known_names
        if unknown_names:
            raise ValueError(f"Unknown scoring functions: {sorted(unknown_names)}")

        tokenizer = SMILES_SPE_Tokenizer(
            str(base_path / "src" / "scoring" / "tokenizer" / "new_vocab.txt"),
            str(base_path / "src" / "scoring" / "tokenizer" / "new_splits.txt"),
        )
        embedding_model = None
        if self.score_func_names:
            embedding_model = AutoModelForMaskedLM.from_pretrained(
                "aaronfeller/PeptideCLM-23M-all"
            ).roformer.to(device).eval()

        binding_affinity1 = None
        binding_affinity2 = None
        if "binding_affinity2" in self.score_func_names:
            if len(prot_seqs) != 2:
                raise ValueError(
                    "binding_affinity2 requires two target protein sequences"
                )
            binding_affinity1 = BindingAffinity(
                prot_seqs[0], tokenizer, base_path, device, embedding_model
            )
            binding_affinity2 = BindingAffinity(
                prot_seqs[1], tokenizer, base_path, device, embedding_model
            )
        elif "binding_affinity1" in self.score_func_names:
            if len(prot_seqs) != 1:
                raise ValueError(
                    "binding_affinity1 requires one target protein sequence"
                )
            binding_affinity1 = BindingAffinity(
                prot_seqs[0], tokenizer, base_path, device, embedding_model
            )

        def build(name, scorer):
            if name not in self.score_func_names:
                return None
            return scorer(
                tokenizer=tokenizer,
                base_path=base_path,
                device=device,
                emb_model=embedding_model,
            )

        self.all_funcs = {
            "binding_affinity1": binding_affinity1,
            "binding_affinity2": binding_affinity2,
            "permeability": build("permeability", Permeability),
            "nonfouling": build("nonfouling", Nonfouling),
            "solubility": build("solubility", Solubility),
            "hemolysis": build("hemolysis", Hemolysis),
        }

    def forward(self, input_seqs):
        if not self.score_func_names:
            return np.empty((len(input_seqs), 0), dtype=np.float32)

        scores = [
            self.all_funcs[name](input_seqs=input_seqs)
            for name in self.score_func_names
        ]
        return np.asarray(scores, dtype=np.float32).T

    def __call__(self, input_seqs: list):
        return self.forward(input_seqs)
