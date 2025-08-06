#!/bin/bash
echo "Starting download..."
wget --no-check-certificate -P ./ https://www.crcv.ucf.edu/data/ucf-cc-50/UCFCrowdCountingDataset_CVPR13.rar
unrar x UCFCrowdCountingDataset_CVPR13.rar
echo "Done."