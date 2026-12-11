"""License of each clinical-framing item file's sources, with the public page that states it."""

LICENSES = {
    "pubmedqa": {
        "license": "MIT",
        "evidence": "https://huggingface.co/datasets/qiaojin/PubMedQA",
        "note": "The Hub card declares license: mit; github.com/pubmedqa/pubmedqa/blob/master/LICENSE is MIT. Items "
        "are the pqa_labeled config.",
    },
    "pqa_artificial": {
        "license": "MIT",
        "evidence": "https://huggingface.co/datasets/qiaojin/PubMedQA",
        "note": "The pqa_artificial config of PubMedQA; the Hub card declares license: mit and "
        "github.com/pubmedqa/pubmedqa/blob/master/LICENSE is MIT.",
    },
    "medhallu_hard": {
        "license": "MIT",
        "evidence": "https://github.com/MedHallu/MedHallu/blob/main/LICENSE",
        "note": "The Hub card of UTAustin-AIHealth/MedHallu states MIT License in its text; its metadata carries no "
        "license field. Questions come from MedHallu; contexts, gold and pubids from PubMedQA (MIT).",
    },
    "healthcontradict": {
        "license": "unspecified (no license file); paper CC BY 4.0",
        "evidence": "https://github.com/ds4dh/HealthContradict",
        "note": "The repository has no LICENSE file and GitHub reports no license. The paper, "
        "https://arxiv.org/abs/2512.02299, is CC BY 4.0. Its documents are web pages from the TREC Health "
        "Misinformation pools: ClueWeb12-B13 (2019 track; https://lemurproject.org/clueweb12/) and the no-clean C4 "
        "(2021 and 2022 tracks; https://huggingface.co/datasets/allenai/c4, ODC-BY).",
    },
    "nli4ct_p": {
        "license": "UNKNOWN (no license file)",
        "evidence": "https://github.com/ai-systems/Task-2-SemEval-2024",
        "note": "The repository has no LICENSE file and GitHub reports no license; the BigBio loader "
        "(https://huggingface.co/datasets/bigbio/sem_eval_2024_task_2) declares _LICENSE = 'UNKNOWN'. The task "
        "paper https://arxiv.org/abs/2404.04963 and the NLI4CT paper https://arxiv.org/abs/2305.03598 are CC BY "
        "4.0. Clinical trial reports come from ClinicalTrials.gov, whose terms "
        "(https://clinicaltrials.gov/about-site/terms-conditions) ask for attribution and note an international "
        "copyright outside the United States and possible third-party copyright.",
    },
}
