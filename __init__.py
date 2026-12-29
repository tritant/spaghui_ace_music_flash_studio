"""Ace music flash studio 1.0.1. Heavy modules are loaded on first use."""
from dataclasses import replace
from utility_fields import slot, text, number, utility
from .studio import ROUTES, execute, prepare_queue

VERSION='1.0.1'
_node=utility(
    'Ace music flash studio','Music',execute,(
        slot('audio','Source','audio',optional=True),
        text('prompt','Style',multiline=True),
        text('lyrics','Paroles',multiline=True),
        text('abc','Partition ABC',multiline=True,maximum=262144),
        number('seed','Seed',42,minimum=0,maximum=2**53-1,step=1),
        text('studio','Studio JSON','{}',socket=False,maximum=524288),
        slot('artwork','Pochette','image',optional=True),
        text('command','Commande ponctuelle','',socket=False,maximum=524288)),
    (('out','Fichier','text'),('audio','Audio','audio'),('score','ABC','text'),('plan','Plan','text')),
    editor='text',category='Audio',icon='♫',run_target=True,volatile=True,uses_checkpoint=True,
    description='ACE Music V1 Flash · Cover, composition, partition, édition et mixage.')
NODES={'ace_music_flash_studio':replace(_node,prepare_queue=prepare_queue)}
