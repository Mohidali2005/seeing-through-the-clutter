import torch
import vqa_scoring

from tangle import config as part1
from tangle import model as qwen


def run_rows(model,processor,prompt,pictures,continuation,make_hook):
    """Answer one batch greedily and score the correct answer teacher forced with the same hook in place"""
    inputs = qwen.batch_inputs(model,processor,prompt,pictures)
    qwen.check_picture(model,inputs)
    positions = qwen.image_positions(model,inputs["input_ids"])
    length = inputs["input_ids"].shape[1]
    with make_hook(positions),torch.no_grad():
        output = model.generate(**inputs,max_new_tokens=part1.MAX_NEW_TOKENS,do_sample=False)
    texts = processor.batch_decode(output[:,length:],skip_special_tokens=True)
    new_tokens = (output[:,length:]!=processor.tokenizer.pad_token_id).sum(1).tolist()
    return {"texts":texts,"new_tokens":new_tokens,**score_rows(model,inputs,positions,continuation,make_hook)}


def with_answer(model,inputs,continuation):
    """The inputs of a batch with the correct answer appended to every row"""
    n = inputs["input_ids"].shape[0]
    target = torch.tensor(continuation,device=model.device)
    out = dict(inputs)
    out["input_ids"] = torch.cat([inputs["input_ids"],target[None].repeat(n,1)],1)
    out["attention_mask"] = torch.cat([inputs["attention_mask"],torch.ones(n,len(continuation),dtype=inputs["attention_mask"].dtype,device=model.device)],1)
    if "mm_token_type_ids" in inputs:
        out["mm_token_type_ids"] = torch.cat([inputs["mm_token_type_ids"],torch.zeros(n,len(continuation),dtype=inputs["mm_token_type_ids"].dtype,device=model.device)],1)
    return out


def answer_logits(model,inputs,continuation):
    """The logits at the positions that predict the answer tokens so they stay small"""
    return model(**with_answer(model,inputs,continuation),use_cache=False,logits_to_keep=len(continuation)+1).logits[:,:-1].float()


def answer_logprob(logits,continuation):
    """Log probability of the whole correct answer for every row"""
    logp = torch.log_softmax(logits,-1)
    target = torch.tensor(continuation,device=logp.device)
    return logp.gather(-1,target[None,:,None].repeat(len(logp),1,1)).squeeze(-1).sum(-1)


def score_rows(model,inputs,positions,continuation,make_hook):
    """Score the correct answer teacher forced for every row of a batch with the hook in place"""
    with make_hook(positions),torch.no_grad():
        logits = answer_logits(model,inputs,continuation)
    target = torch.tensor(continuation,device=logits.device)
    greedy_gold = (torch.log_softmax(logits,-1).argmax(-1)==target).all(-1).tolist()
    return {"logprob":answer_logprob(logits,continuation).tolist(),"greedy_gold":greedy_gold,"logits":logits}


def continuation_of(processor,row,prefill,end_id):
    """The tokens of the correct answer after the prefill followed by the end of the turn"""
    assert row["answer"].startswith(prefill),"the answer must start with the prefill"
    return processor.tokenizer(row["answer"][len(prefill):],add_special_tokens=False).input_ids+[end_id]


def table_rows(names,run,row,prefill,model_name,dataset,checks,counts):
    """Score every answer of one batch and lay the rows out like the part 1 swap table"""
    truth = vqa_scoring.counts_from_row(row)
    out = []
    for i,name in enumerate(names):
        answer = prefill+run["texts"][i].rstrip()
        scored = vqa_scoring.score_answer(answer,truth)
        out.append({
            "model":model_name,"dataset":dataset,"image_id":row["image_id"],"scene_id":int(row["scene_id"]),
            "version":row["version"],"split":row["split"],"condition":name,
            "answer":answer,"parsed":scored["parsed"],"exact_match":scored["exact_match"],
            "abs_error":scored["abs_error"],"total_bias":scored["total_bias"],"new_tokens":run["new_tokens"][i],
            "logprob":round(run["logprob"][i],5),"greedy_gold":run["greedy_gold"][i],"check_diff":checks.get(name,""),
            **counts,
        })
    return out
