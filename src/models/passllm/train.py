"""Course adaptation of PassLLM: original Mistral base + NF4 QLoRA, no teacher."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from core import character_vocab, encode_password, pad_batch, read_records, checked_resume, sha256, write_json

ROOT=Path(__file__).resolve().parent

class PasswordCollator:
    def __init__(self,pad_token): self.pad_token=pad_token
    def __call__(self,features):
        import torch
        return {k:torch.tensor(v,dtype=torch.long) for k,v in pad_batch(features,self.pad_token).items()}

def training_arguments(config, output, cpu_test=False):
    from transformers import TrainingArguments
    return TrainingArguments(
        output_dir=str(output), num_train_epochs=config['epochs'],
        per_device_train_batch_size=config['micro_batch'],
        gradient_accumulation_steps=config['gradient_accumulation'],
        learning_rate=config['learning_rate'],weight_decay=config['weight_decay'],
        warmup_ratio=config['warmup_ratio'],lr_scheduler_type=config['scheduler'],
        optim='adamw_torch',bf16=not cpu_test,fp16=False,tf32=not cpu_test,
        gradient_checkpointing=not cpu_test,
        gradient_checkpointing_kwargs={'use_reentrant':False} if not cpu_test else None,
        eval_strategy='no',save_strategy='steps',save_steps=config['save_steps'],
        save_total_limit=config['save_total_limit'],save_safetensors=True,
        logging_steps=1,logging_first_step=True,report_to='none',
        seed=config['seed'],data_seed=config['data_seed'],
        dataloader_num_workers=0,dataloader_pin_memory=not cpu_test,
        remove_unused_columns=False,max_grad_norm=1.0,
        use_cpu=cpu_test,disable_tqdm=cpu_test
    )

def main(args):
    import torch
    import transformers
    import peft
    from datasets import Dataset
    from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig,Trainer,TrainerCallback,set_seed
    from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
    config_path=Path(args.config).resolve()
    os.chdir(ROOT)
    cfg=json.loads(config_path.read_text(encoding='utf-8-sig'))
    os.environ['PASSLLM_UPSTREAM']=str((ROOT/cfg['upstream_dir']).resolve())
    if cfg['micro_batch']*cfg['gradient_accumulation'] != 1024:
        raise ValueError('Keep effective single-GPU batch=1024 for this recipe')
    from prepare_data import verify
    verify()
    model_dir=Path(os.environ.get('PASSLLM_BASE_MODEL', ROOT/cfg['model_dir'])).resolve()
    if not (model_dir/'model.safetensors.index.json').exists():
        raise RuntimeError('Run download_model.py first; Mistral shards absent')
    model_manifest=json.loads((model_dir/'download_manifest.json').read_text())
    if model_manifest['revision'] != cfg['model_revision']:
        raise RuntimeError('Model revision mismatch')
    for f in model_manifest['files']:
        if not (model_dir/f['name']).is_file() or (model_dir/f['name']).stat().st_size != f['bytes']:
            raise RuntimeError('Model missing/truncated; rerun download_model.py')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('A BF16-capable CUDA GPU is required')
    if int(os.environ.get('WORLD_SIZE','1')) != 1:
        raise RuntimeError('This package is configured for one GPU, not torchrun/DDP')
    device=torch.cuda.get_device_properties(0)
    print(f'GPU={device.name}; VRAM={device.total_memory/1024**3:.2f} GiB; torch={torch.__version__}',flush=True)
    output=ROOT/cfg['output_dir']
    train_file=(ROOT/cfg['train_file']).resolve()
    official=(Path(__file__).resolve().parents[3]/'data'/'processed'/'train'/f"{cfg['dataset']}_train.txt").resolve()
    if train_file != official or sha256(train_file) != __import__('prepare_data').EXPECTED[f"train/{cfg['dataset']}_train.txt"]:
        raise RuntimeError('PassLLM training input must be the unchanged official course split')
    fingerprint={'config':cfg,'train_sha256':sha256(train_file),
                 'training_code_sha256':sha256(ROOT/'train.py'),'core_code_sha256':sha256(ROOT/'core.py'),
                 'tokenizer_sha256':sha256(model_dir/'tokenizer_config.json'),
                 'recipe':'PassLLM QLoRA NF4 double-quant; BF16; no validation; character-level v1'}
    signature=hashlib.sha256(json.dumps(fingerprint,sort_keys=True).encode()).hexdigest()
    identity=output/'run_identity.json'
    if identity.exists():
        if json.loads(identity.read_text())['signature'] != signature:
            raise RuntimeError('Run config/data changed: use a NEW output_dir; do not mix checkpoints')
    elif output.exists() and any(output.iterdir()):
        raise RuntimeError('Existing output has no identity; choose a NEW output_dir')
    if (output/'COMPLETE.json').exists():
        if not (output/'final/adapter_model.safetensors').is_file():
            raise RuntimeError('Completed marker exists but final adapter is absent')
        print(f'Already complete: {output}; skipped',flush=True)
        return
    resume=checked_resume(output,args.resume)
    output.mkdir(parents=True,exist_ok=True)
    write_json(identity,{'signature':signature,**fingerprint})
    write_json(output/'environment.json',{'python':sys.version,'torch':torch.__version__,'transformers':transformers.__version__,
        'peft':peft.__version__,'gpu':device.name,'vram_bytes':device.total_memory,'resume':resume})
    set_seed(cfg['seed'])
    tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
    tokenizer.pad_token=tokenizer.eos_token
    tokenizer.padding_side='right'
    vocab=character_vocab(tokenizer)
    write_json(output/'character_vocab.json',vocab)
    rows=list(read_records(train_file))
    if len(rows) != cfg['train_records']: raise ValueError('Unexpected training record count')
    print(f'Train records={len(rows)}; effective batch=1024; epochs={cfg["epochs"]}; no held-out validation',flush=True)
    ds=Dataset.from_dict({'password':rows})
    del rows
    ds=ds.map(lambda row:encode_password(row['password'],tokenizer,vocab),remove_columns=['password'],
              desc='Character encoding',load_from_cache_file=False)
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
        bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    model=AutoModelForCausalLM.from_pretrained(model_dir,local_files_only=True,
        quantization_config=quant,device_map={'':0},torch_dtype=torch.bfloat16,attn_implementation='sdpa')
    model.config.use_cache=False
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant':False})
    lora=LoraConfig(task_type='CAUSAL_LM',r=cfg['rank'],lora_alpha=cfg['lora_alpha'],
        lora_dropout=cfg['lora_dropout'],target_modules=cfg['target_modules'],bias='none')
    model=get_peft_model(model,lora)
    model.print_trainable_parameters()
    class Progress(TrainerCallback):
        def on_log(self,args,state,control,logs=None,**kwargs):
            data={'step':state.global_step,'max_steps':state.max_steps,'epoch':state.epoch,**(logs or {}),
                'gpu_allocated_GiB':torch.cuda.memory_allocated()/1024**3,
                'gpu_peak_GiB':torch.cuda.max_memory_allocated()/1024**3}
            write_json(output/'progress.json',data)
            print(json.dumps(data),flush=True)
    trainer=Trainer(model=model,args=training_arguments(cfg,output),train_dataset=ds,
        data_collator=PasswordCollator(tokenizer.pad_token_id),callbacks=[Progress()])
    start=time.time()
    result=trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(str(output/'final'))
    tokenizer.save_pretrained(output/'final')
    trainer.save_state()
    write_json(output/'COMPLETE.json',{'status':'complete','signature':signature,
        'session_seconds':time.time()-start,'global_step':trainer.state.global_step,'metrics':result.metrics,
        'peak_gpu_allocated_GiB':torch.cuda.max_memory_allocated()/1024**3,
        'adapter_sha256':sha256(output/'final/adapter_model.safetensors')})
    print(f'COMPLETE {output}/final',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True)
    p.add_argument('--resume',default='auto',help='auto | never | path inside output directory')
    main(p.parse_args())
