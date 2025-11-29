#!/bin/bash
#PBS -N test
#PBS -l select=1:ngpus=4
#PBS -l walltime=1:00:00
#PBS -j oe
#PBS -o output.txt
#PBS -P 13003073
#PBS -q normal
###PBS -q ai 

cd $PBS_O_WORKDIR

#module load miniforge3/24.3.0
#conda activate pytorch

#seed=(43526 674768 21790)
seed=(43526)

for i in {0..0};do
        echo set seed ${seed[$i]},  ....
	#torchrun --nproc_per_node=4  train.py 0 20 4 ${seed[$i]} > t
	torchrun --nproc_per_node=4  train.py 20 24 4 ${seed[$i]} checkpoint_epoch_20.pth > t
done
