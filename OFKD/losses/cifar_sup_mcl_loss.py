import torch
from torch import nn
import math
import torch.nn.functional as F


class SupMCL(nn.Module):
    def __init__(self, args):
        super(SupMCL, self).__init__()
        self.number_net = args.number_net
        self.feat_dim = args.feat_dim
        self.args = args
        self.kl = KLDiv(T=args.kd_T)

    def forward(self, f):
        batchSize = f[0].size(0)

        # labels = labels.unsqueeze(0)
        # intra_mask = torch.eq(labels, labels.T).float() - torch.eye(labels.size(1)).cuda()
        # inter_mask = torch.eq(labels, labels.T).float()
        # diag_mask = (1. - torch.eye(labels.size(1)).cuda())

        # 不同网络：
        # for i in range(self.number_net):
        #     for j in range(i + 1, self.number_net):
        #         cos_simi_ij = torch.div(
        #             torch.mm(embeddings[i], embeddings[j].T),
        #             self.args.tau)
        #         inter_logits.append(cos_simi_ij)

        #         cos_simi_ji = torch.div(
        #             torch.mm(embeddings[j], embeddings[i].T),
        #             self.args.tau)
        #         inter_logits.append(cos_simi_ji)

        #         soft_icl_loss += self.kl(cos_simi_ij, cos_simi_ji.detach())
        #         soft_icl_loss += self.kl(cos_simi_ji, cos_simi_ij.detach())
        # # 同一网络：
        loss = 0
        loss1 = 0
        # for i in range(2):                                                                                                 
        #     s1 = torch.mm(f[i], f[i+1].T)
        #     s2 = torch.mm(f[i+3], f[i+4].T)
        #     loss = loss + torch.mean(1.0 - F.cosine_similarity(s1, s2))
        for i in range(2):                                                                                                 
            s1 = torch.mm(f[i], f[i+1].T)
            s2 = torch.mm(f[i+1], f[i].T)
            loss = loss + 1/2 * self.kl(s1, s2.detach())
            loss = loss + 1/2 * self.kl(s2, s1.detach())
        loss = loss/2

        for j in range(3,5,1):                                                                                                 
            s1 = torch.mm(f[j], f[j+1].T)
            s2 = torch.mm(f[j+1], f[j].T)
            loss1 = loss1 + 1/2 * self.kl(s1, s2.detach())
            loss1 = loss1 + 1/2 * self.kl(s2, s1.detach())
        loss1 = loss1/2

        loss_t = loss + loss1

        # for i in range(self.number_net-1):
        #     cos_simi_ij = torch.div(
        #         torch.mm(c[i], c[i+1].T),
        #         self.args.tau)
        #     inter_logits.append(cos_simi_ij)
        #
        #     cos_simi_ji = torch.div(
        #         torch.mm(c[i+1], c[i].T),
        #         self.args.tau)
        #     inter_logits.append(cos_simi_ji)
        #
        #     soft_icl_loss += self.kl(cos_simi_ij, cos_simi_ji.detach())
        #     soft_icl_loss += self.kl(cos_simi_ji, cos_simi_ij.detach())

        # #不同网络和总特征：
        #         for i in range(self.number_net):
        #                 cos_t_ij = torch.div(
        #                     torch.mm(totalfeature, f_t[i].T),
        #                     self.args.tau)
        #                 # inter_logits.append(cos_simi_ij)

        #                 cos_t_ji = torch.div(
        #                     torch.mm(f_t[i], totalfeature.T),
        #                     self.args.tau)
        #                 # inter_logits.append(cos_t_ji)

        #                 soft_icl_loss += self.kl(cos_t_ij, cos_t_ji.detach())
        #                 soft_icl_loss += self.kl(cos_t_ji, cos_t_ij.detach())

        # icl_loss = 0.
        # for logit in inter_logits:
        #     log_prob = logit - torch.log((torch.exp(logit) * diag_mask).sum(1, keepdim=True))
        #     mean_log_prob_pos = (intra_mask * log_prob).sum(1) / intra_mask.sum(1)
        #     icl_loss += - mean_log_prob_pos.mean()

        # intra_logits = []
        # for i in range(self.number_net):
        #     cos_simi = torch.div(
        #         torch.mm(embeddings[i], embeddings[i].T),
        #         self.args.tau)
        #     intra_logits.append(cos_simi)

        # soft_vcl_loss = 0.
        # for i in range(self.number_net):
        #     for j in range(self.number_net):
        #         if i != j:
        #             soft_vcl_loss += self.kl(intra_logits[i], intra_logits[j].detach())

        # vcl_loss = 0.
        # for logit in intra_logits:
        #     log_prob = logit - torch.log((torch.exp(logit) * diag_mask).sum(1, keepdim=True))
        #     mean_log_prob_pos = (intra_mask * log_prob).sum(1) / intra_mask.sum(1)
        #     vcl_loss += - mean_log_prob_pos.mean()

        return loss_t


class Sup_MCL_Loss(nn.Module):
    def __init__(self, args):
        super(Sup_MCL_Loss, self).__init__()
        self.embed_list = nn.ModuleList([])
        self.f_list = nn.ModuleList([])
        # self.c_list = nn.ModuleList([])
        # self.f_t_list=nn.ModuleList([])
        # self.totalfeature_list=nn.ModuleList([])
        self.args = args

        for i in range(args.number_net):
            self.embed_list.append(Embed(args.rep_dim[i], args.feat_dim))
        #     self.f_t_list.append(Embed(args.rep_dime[i], args.feat_dim))
        for j in range(args.number_net*3):
            self.f_list.append(Embed(args.rep_dimen[j], args.feat_dim))
        # for m in range(args.number_net):
        #     self.c_list.append(Embed(args.rep_dime[m], args.feat_dim))
        # self.totalfeature_list.append(Embed(args.rep_dimtotal[0], args.feat_dim))
        self.f = t(self.args.batch_size, self.args.num_classes)
        self.sim = SupMCL(self.args)

    def forward(self, embeddings, f):

        for i in range(self.args.number_net):
            embeddings[i] = self.embed_list[i](embeddings[i])
        #     f_t[i] = self.f_t_list[i](f_t[i])
        for j in range(self.args.number_net*3):
            f[j]=self.f_list[j](f[j])
        # for m in range(self.args.number_net):
        #     c[m] = self.c_list[m](c[m])
        # # totalfeature=self.totalfeature_list[0](totalfeature)
        x_f = self.f(embeddings)
        sim_loss = self.sim(f)

        return x_f, sim_loss
    
class t(nn.Module):
    def __init__(self, batch_size, classes):
        super(t, self).__init__()
        self.fc = nn.Linear(batch_size, classes)

    def forward(self, embeddings):
        x_3 = []
        for i in range(len(embeddings)):
            x = torch.mm(embeddings[i], embeddings[i].T)
            x_3.append(self.fc(x))
        return x_3

# class relation(nn.Module):
#     def __init__(self,args):
#         super(relation, self).__init__()
#         self.args = args
#         self.loss_fn2 = torch.nn.MSELoss(reduction='mean')

#     def forward(self, f):
#         loss = 0
#         for i in range(int(len(f)/self.args.number_net)):
#             x = f[i]
#             y = f[i+3]
#             # N, c = x.size()
#             # x = x.reshape(N, 1, c) 
#             # x = F.normalize(x, p=2, dim=1)
#             c = torch.mm(x,x.T)
#             m, n = c.size()
#             C = torch.eye(m,n).cuda()
#             # C_all = torch.tensor([]).cuda()
#             loss = loss + self.loss_fn2(c,C)/self.args.number_net

#             c = torch.mm(y,y.T)
#             m, n = c.size()
#             C = torch.eye(m,n).cuda()
#             # C_all = torch.tensor([]).cuda()
#             loss = loss + self.loss_fn2(c,C)/self.args.number_net

#         return loss

class Embed(nn.Module):
    """Embedding module"""

    def __init__(self, dim_in=1024, dim_out=128):
        super(Embed, self).__init__()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.proj_head = nn.Sequential(
            nn.Linear(dim_in, dim_out),
            nn.ReLU(inplace=True),
            nn.Linear(dim_out, dim_out)
        )
        self.l2norm = Normalize(2)

    def forward(self, x):
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)     
        x = self.proj_head(x)
        x = self.l2norm(x)
        return x

class Normalize(nn.Module):
    """normalization layer"""

    def __init__(self, power=2):
        super(Normalize, self).__init__()
        self.power = power

    def forward(self, x):
        norm = x.pow(self.power).sum(1, keepdim=True).pow(1. / self.power)  # l2范数
        out = x.div(norm)
        return out


class KLDiv(nn.Module):
    """Distilling the Knowledge in a Neural Network"""

    def __init__(self, T):
        super(KLDiv, self).__init__()
        self.T = T

    def forward(self, y_s, y_t):
        p_s = F.log_softmax(y_s / self.T, dim=1)
        p_t = F.softmax(y_t / self.T, dim=1)
        loss = F.kl_div(p_s, p_t, reduction='batchmean') * (self.T ** 2)
        return loss

class f_loss(nn.Module):
    def __init__(self, args):
        super(f_loss, self).__init__()
        self.args = args

    def forward(self, f):
        loss = 0
        for i in range(3):
            b, c, h, w = f[i].shape
            logit1 = torch.reshape(f[i], (b, c, h*w))
            logit2 = torch.reshape(f[i+3], (b, c, h*w))

            s2 = torch.bmm(logit2, logit2.permute(0,2,1))
            s2 = torch.nn.functional.normalize(s2, dim = 2)

            s1 = torch.bmm(logit1, logit1.permute(0,2,1))
            s1 = torch.nn.functional.normalize(s1, dim = 2)

            G_diff = s1 - s2
            loss = loss + 1 * (G_diff * G_diff).view(b, -1).sum() / (c*b)
        return loss