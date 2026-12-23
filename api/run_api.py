#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 10:57:00 2026

@author: hounsousamuel
"""

import sys
import time
import nest_asyncio
from contextguard.api.config import IP, PORT
from contextguard.api.main_api import start, app
from contextguard._vendor.signal_manager import signal_manager
from contextguard._vendor.logger import get_logger

logger = get_logger("contextguard")

def run_api():
    thread, server = start(app, host=IP, port=PORT)
    thread.start()
    time.sleep(2)
    
    def signal_handler(sig, frame):
        logger.info('Signal envoyé : ', sig)
        server.should_exit = True
        thread.join(2)
        sys.exit(0)
        
    signal_manager(signal_handler)
    
    logger.info('API lancé à : ', time.ctime())
    start_time = time.time()
    
    while True:
        try:
            time.sleep(1)
            elapsed = time.time() - start_time
            print(f'API lancé depuis :  {elapsed:.2f} {"seconde" if elapsed < 2 else "secondes"} ({elapsed / 60 :.2f} {"minute" if elapsed / 60 < 2 else "minutes"})', end="\r")
            
        except KeyboardInterrupt:
            logger.info('Interruption , sortie !')
            break
        except Exception:
            break
    
    logger.info('Fermeture API à : ', time.ctime())
    
if __name__ == '__main__':
    nest_asyncio.apply()
    run_api()
    
    