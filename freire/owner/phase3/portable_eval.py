"""Score one official Inkling Chat checkpoint in the public Halo image."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from freire_data import REVISION, chat_final, load_model


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--adapter",default="original")
    cli.add_argument("--suite",choices=("dev","holdout"),required=True)
    cli.add_argument("--prompts",type=Path,required=True)
    cli.add_argument("--gold",type=Path,required=True)
    cli.add_argument("--requests",type=Path)
    cli.add_argument("--registration",type=Path,required=True)
    cli.add_argument("--answers",type=Path,required=True)
    args=cli.parse_args()
    if sys.platform != "linux":
        raise RuntimeError("Run the evaluation in the Linux GPU environment")

    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"phase2"))
    from evaluate import SEEDS,jsonl,score
    import torch
    from transformers import GenerationConfig

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required before loading weights")

    suite=json.loads(args.registration.read_text())["splits"][args.suite]
    for key,path in (("prompt_sha256",args.prompts),("gold_sha256",args.gold)):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=suite[key]:
            raise ValueError(f"Unexpected frozen {path.name}")
    prompts=list(jsonl(args.prompts))
    tokenizer,model=load_model(None if args.adapter=="original" else args.adapter)
    if args.requests:
        if args.suite == "dev" and hashlib.sha256(args.requests.read_bytes()).hexdigest() != "ac82ea7ed420b76c09aa1a6a99e25acfd928c544ca94c791545bf8c5404eb3c2":
            raise ValueError("Unexpected registered development request file")
        requests=list(jsonl(args.requests))
        if any(row["model_revision"]!=REVISION for row in requests):
            raise ValueError("Prepared requests target a different model revision")
    else:
        requests=[]
        for item in prompts:
            text=tokenizer.apply_chat_template([{"role":"user","content":item["prompt"]}],tokenize=False,
                                                add_generation_prompt=True,reasoning_effort="low")
            ids=tokenizer(text,add_special_tokens=False)["input_ids"]
            requests.extend({"item_id":item["id"],"seed":seed,"input_ids":ids} for seed in SEEDS)
    expected={(row["id"],seed) for row in prompts for seed in SEEDS}
    if {(row["item_id"],row["seed"]) for row in requests}!=expected or len(requests)!=len(expected):
        raise ValueError("Incomplete prepared request grid")

    config=GenerationConfig(do_sample=True,top_k=0,top_p=0.95,temperature=0.7,use_cache=True,max_new_tokens=384,
                            eos_token_id=tokenizer.eos_token_id,pad_token_id=tokenizer.pad_token_id)
    with args.answers.open("x",encoding="utf-8",buffering=1) as result:
        for seed in SEEDS:
            group=[item for item in requests if item["seed"]==seed]
            for offset in range(0,len(group),8):
                batch=group[offset:offset+8]
                inputs=tokenizer.pad({"input_ids":[row["input_ids"] for row in batch]},return_tensors="pt").to("cuda:0")
                torch.manual_seed(seed)
                with torch.inference_mode():
                    ids=model.generate(**inputs,generation_config=config)[:,inputs.input_ids.shape[-1]:].tolist()
                for item,tokens in zip(batch,ids,strict=True):
                    answer={"item_id":item["item_id"],"seed":seed,"output":chat_final(tokenizer,tokens)}
                    result.write(json.dumps(answer,ensure_ascii=False)+"\n")
    score(argparse.Namespace(prompts=args.prompts,gold=args.gold,responses=args.answers,model=args.adapter))


if __name__=="__main__":
    main()
