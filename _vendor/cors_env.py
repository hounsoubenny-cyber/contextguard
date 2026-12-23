#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Dec 19 09:27:02 2026

@author: hounsousamuel
"""

import os
ENV_ALLOWED_ORIGINS_KEY = "OBSIDIAN_ALLOWED_ORIGINS_KEY"
ENV_ALLOWED_ORIGINS = os.environ.get(ENV_ALLOWED_ORIGINS_KEY, "OBSIDIAN_ALLOWED_ORIGINS")
