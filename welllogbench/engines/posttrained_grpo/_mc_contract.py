"""Frozen campaign helpers: training prompt contract and stage-1 output gates."""
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import threading
import time

from training_preamble import build_user_preamble
from _answer_sanitize import parse_answer, gate_stage1, looks_like_unclosed_cot

ASSETS = json.loads((Path(__file__).parent / 'training_contract.json').read_text())
LOCK = threading.Lock()


def align_prompt(kind, question, names, index, formation, system, user):
    category = os.environ['EVAL_CATEGORY']
    contract = ASSETS[kind + '/' + category]
    unit = names[index]
    system = contract['system'].format(formation=formation, unit=unit)
    marker = 'DATA AVAILABLE ('
    assert user.count(marker) == 1, 'Missing or ambiguous stage-1 context'
    data = marker + user.split(marker, 1)[1]
    from _td3_assets import _depth_units        # your own wells: their depth unit (no change for the benchmark)
    user = (build_user_preamble(kind, question, formation, unit, ', '.join(names))
            + '\n\n' + _depth_units(contract['units']) + '\n\n\n' + data.rstrip())
    assert system and question in user and '**YOUR TASK:**' in user
    return system, user


def clean_stage1(raw, finish_reason):
    if finish_reason != 'stop':
        raise ValueError('Non-stop completion: ' + str(finish_reason))
    clean = parse_answer(raw or '')
    if not clean:
        raise ValueError('Empty answer after CoT/artifact stripping')
    if re.search(r'</?think(?:_fast)?>|<\|(?:im_start|im_end|begin_of_text)\|>|</?ifm\|think>|<\|ifm\|[a-z_]+\|>', clean, re.I):   # K2H copy: + ifm tags
        raise ValueError('Unremoved reasoning or control token')
    if looks_like_unclosed_cot(clean):
        raise ValueError('Unclosed reasoning prose')
    gate_stage1([clean], min_len=500)
    return clean


def validate_response(system, user, response):
    choice = response.choices[0]
    raw = choice.message.content
    finish = choice.finish_reason
    try:
        clean = clean_stage1(raw, finish)
        error = None
    except (ValueError, RuntimeError) as exc:
        clean, error = None, str(exc)
    record = {'system': system, 'user': user, 'raw_content': raw,
              'reasoning_content': getattr(choice.message, 'reasoning_content', None),
              'finish_reason': finish, 'answer': clean, 'error': error,
              'model': response.model, 'time': time.time()}
    root = Path(os.environ['MC_AUDIT_ROOT'])
    root.mkdir(parents=True, exist_ok=True)
    with LOCK, (root / f"requests_{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl").open('a') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')
    if error:
        print('[STAGE1_REJECT]', error, flush=True)
    else:
        print('[STAGE1_ACCEPT] clean_chars=' + str(len(clean)), flush=True)
    return clean


def retry_stage1(func):
    signature = inspect.signature(func)

    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        bound = signature.bind(*args, **kwargs).arguments
        user = bound['user_prompt']
        if '**YOUR TASK:**' not in user or 'DATA AVAILABLE (' not in user:
            return func(*args, **kwargs)
        system = bound['system_message']
        assert system, 'Training-aligned stage-1 must retain the system message'
        key = hashlib.sha256((system + '\0' + user).encode()).hexdigest()
        root = Path(os.environ['MC_AUDIT_ROOT']) / 'unit_cache'
        root.mkdir(parents=True, exist_ok=True)
        cache = root / (key + '.json')
        if cache.exists():
            return clean_stage1(json.loads(cache.read_text())['answer'], 'stop')
        for attempt in range(3):
            answer = func(*args, **kwargs)
            if answer:
                temp = cache.with_suffix(f'.{os.getpid()}.{threading.get_ident()}.tmp')
                temp.write_text(json.dumps({'answer': answer, 'system': system, 'user': user}))
                temp.replace(cache)
                return answer
            print(f'[STAGE1_RETRY] failed attempt {attempt + 1}/3', flush=True)
        return None
    return wrapped
