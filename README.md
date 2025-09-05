# Recurrent State Encoders for Efficient Neural Combinatorial Optimization

For installation, you can find the packages and versions we used in the requirements.txt file

Download our data here:
https://drive.google.com/file/d/1kEeMMWTU6UMV2-KnQYFrCXNQ8N02stIP/view?usp=drive_link

Download our models here:
https://drive.google.com/file/d/1K3s3Six4TNC3NDlfyhHrvR2UPJvOiOn_/view?usp=sharing

Training a base model:
```
python train.py --problem tsp --train_dataset train_data_path --val_dataset val_data_path --output_dir project_data/ --train_batch_size 512 --val_batch_size 64 --nb_total_epochs 1500 --optimizer schedulefree --lr 1e-3 --lls_training_strategy lls-freeze --reembed_steps 1 --norm rms --warmup_steps 5000
```
Training a recurrent encoder:
```
python train.py --problem tsp --train_dataset train_data_path --val_dataset val_data_path --output_dir project_data/ --train_batch_size 128 --val_batch_size 64 --nb_total_epochs 1500 --optimizer schedulefree --lr 1e-3 --lls_training_strategy lls-only --reembed_steps 1 10 100 --norm rms --pre_norm --lls_emb_size 192 --lls_dim_ff 512 --lls_nb_layers 3 --lls_nb_heads 12 --warmup_steps 5000 --max_seq_len 10 --pretrained_model path_to_base_model
```

Testing a model with beam search:
```
python test.py --problem tsp --test_dataset test_data_path --output_dir project_data/ --pretrained_model path_to_model --test_batch_size 1 --reembed_steps 10 --beam_size 16
```
Using large neighborhood search:
```
python test_lns.py --problem tsp --test_dataset test_data_path --output_dir project_data/ --pretrained_model path_to_model --test_batch_size 1 --min_max --recenter --lns_subproblem_size 100 --lns_beam_size_init 16 --lns_beam_size_subproblems 64 --lns_reembed_steps_subproblems 1000 --lns_reembed_steps_init 1000 --lns_max_steps 100
```

We also thank the developers of [BQ](https://github.com/naver/bq-nco) of which some of the source code is based on.