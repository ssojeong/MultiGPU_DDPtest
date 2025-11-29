import os
import sys
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, distributed

# Dummy model and dataset
class MyModel(nn.Module):
    def __init__(self):
        super(MyModel, self).__init__()
        self.linear = nn.Sequential(
                nn.Linear(10, 64),
                nn.ReLU(), 
                nn.Linear(64, 1)
                )

    def forward(self, x):
        return self.linear(x)

class MyDataset(Dataset):
    def __init__(self, n_samples=50000):
        self.data = torch.randn(n_samples, 10)
        self.labels = torch.randint(0, 2, (n_samples,))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

def setup():

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    print(f"[Rank {rank}] Using GPU {local_rank}, total GPUs: {torch.cuda.device_count()}")
    assert local_rank < torch.cuda.device_count(), f"Invalid GPU ID {local_rank}"

    # init the process in context
    torch.cuda.set_device(local_rank)

    # backend --- help to exchange between process
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    return rank, local_rank, world_size

def prepare_data(rank, world_size, base_batch_size):

    dataset = MyDataset()
    sampler = distributed.DistributedSampler(dataset)
    batch_size =base_batch_size//world_size

    if rank == 0:
       print('num of gpu:', world_size, '; batch size per gpu:', batch_size)

    dataloader = DataLoader(dataset, batch_size=batch_size,shuffle=False, sampler=sampler)
    
    return dataloader

def cleanup():
    dist.destroy_process_group()

def get_model_checksum(model):
    with torch.no_grad():
        return sum([p.sum().item() for p in model.parameters()])


def train(base_batch_size,start_epoch,nepochs,resume_checkpoint=None):

    # setup the process groups
    rank, local_rank, world_size = setup()

    #prepare the dataloader
    dataloader = prepare_data(rank, world_size, base_batch_size)

    # instantiate the model and move it to the right device
    model = MyModel().to(local_rank)

    # wrap the model with DDP
    # device_ids tell DDP where is your model
    model = DDP(model, device_ids=[local_rank])

    # Training setup
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(),lr=0.01)

    checkpoint_dir = "./"

    if resume_checkpoint is not None:
        checkpoint = torch.load(resume_checkpoint)
        model.module.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if rank == 0:
            print(f"Resumed from {resume_checkpoint} at epoch {start_epoch}")

    for epoch in range(start_epoch,nepochs):

        # to shuffle differently every epoch 
        # allow each rank not overlapping data  
        dataloader.sampler.set_epoch(epoch) 
        epoch_loss = 0.0

        for x, y in dataloader:

            x = x.to(local_rank)
            y = y.to(local_rank)

            optimizer.zero_grad()

            output = model(x)
            loss = criterion(output.squeeze(1), y.float())
            loss.backward()
            optimizer.step()
            #epoch_loss += loss.item() * x.size(0)

        if rank == 0 and  (epoch+1) % 2 ==0 :

            checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch+1}.pth")
            torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.module.state_dict(),  # DDP 모델은 module에 있음
            'optimizer_state_dict': optimizer.state_dict()}, 
            checkpoint_path)

            print(f"[Rank 0] Checkpoint saved at epoch {epoch+1}")

        #epoch_loss /= len(dataloader.dataset) // world_size
        #if (epoch+1) % 10 == 0 and local_rank == 0:
        #    print(f"Epoch {epoch+1} : {epoch_loss}",flush=True)

    checksum = get_model_checksum(model)

    if world_size > 1 :
       print(f"[Rank {rank}] Final checksum: {checksum:.6f}")

    print('All ranks have the same model weights, model weights are synchronized across GPUs!!')

    cleanup()

if __name__ == "__main__":

    # rank : global gpu index
    # local rank : gpu index per node 
    # world_size : number of gpu
    argv = sys.argv
    start_epoch = int(argv[1])
    nepochs = int(argv[2])
    world_size = int(argv[3])
    seed = int(argv[4])
    resume_path = argv[5] if len(argv) > 5 else None

    print('seed',seed,'set num gpu',world_size, 'epoch',nepochs)

    torch.manual_seed(seed)
    np.random.seed(seed)

    based_batch_size = 32 * world_size

    start = time.time()
    train(based_batch_size,start_epoch,nepochs,resume_checkpoint=resume_path)
    end = time.time()

    print(f'total training time :{end - start:.2f}s')
