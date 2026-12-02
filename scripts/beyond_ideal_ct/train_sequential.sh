python deconvolve_2detect.py &> Deconvolve_2DeteCT_Detector2.out

python train_sequential.py S2I 1 raw &> Mode1_Raw_30im100ep_S2I_Batchsize_2.out
python train_sequential.py P2P 1 raw &> Mode1_Raw_30im100ep_P2P_Batchsize_2.out
python train_sequential.py S2I 2 raw &> Mode2_Raw_30im100ep_S2I_Batchsize_2.out
python train_sequential.py P2P 2 raw &> Mode2_Raw_30im100ep_P2P_Batchsize_2.out
python train_sequential.py S2I 3 raw &> Mode3_Raw_30im100ep_S2I_Batchsize_2.out
python train_sequential.py P2P 3 raw &> Mode3_Raw_30im100ep_P2P_Batchsize_2.out

python train_sequential.py S2I 1 deconvolved &> Mode1_Deconvolved_30im100ep_S2I_Batchsize_2.out
python train_sequential.py P2P 1 deconvolved &> Mode1_Deconvolved_30im100ep_P2P_Batchsize_2.out
python train_sequential.py S2I 2 deconvolved &> Mode2_Deconvolved_30im100ep_S2I_Batchsize_2.out
python train_sequential.py P2P 2 deconvolved &> Mode2_Deconvolved_30im100ep_P2P_Batchsize_2.out
python train_sequential.py S2I 3 deconvolved &> Mode3_Deconvolved_30im100ep_S2I_Batchsize_2.out
python train_sequential.py P2P 3 deconvolved &> Mode3_Deconvolved_30im100ep_P2P_Batchsize_2.out

python evaluate_sequential.py 1 &> Mode1_Evaluation_30im100ep.out
python evaluate_sequential.py 2 &> Mode2_Evaluation_30im100ep.out
python evaluate_sequential.py 3 &> Mode3_Evaluation_30im100ep.out
