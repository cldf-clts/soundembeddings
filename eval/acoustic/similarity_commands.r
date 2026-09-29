
#READ THE FILE
phon.data <- read.table('similarity_aggregated.csv', sep='\t', h=T)
# This includes data for 51 segments (averaged across 27 tokens per segment):
#  - four articulatory measurements (nasal airflow, oral airflow, vocal fold contact area, and larynx height)
#  - the first 16 principal components based on the acoustic distance data (accounts for 95.4% of variance)
#  - the first 16 principal components based on the vocal tract shape distance data (accounts for 94.5% of variance)

#MAKE DISTANCE MATRICES
segments <- phon.data$segment
airflow.matrix <- as.matrix(dist(cbind(phon.data[,2], phon.data[,4]), method="euclidean"))
larynx.matrix <- as.matrix(dist(cbind(phon.data[,3], phon.data[,5]), method="euclidean"))
ac.matrix <- as.matrix(dist(phon.data[,6:21], method="euclidean"))
vt.matrix <- as.matrix(dist(phon.data[,22:37], method="euclidean"))

#FUNCTION TO PLOT TWO PHONETIC DIMENSIONS
phon.plot <- function(dim1, dim2){
    plot(phon.data[,which(colnames(phon.data)==dim1)], 
         phon.data[,which(colnames(phon.data)==dim2)],
         main=paste("Phonetic distance:",dim1,"x",dim2), 
         xlab=dim1, ylab=dim2, type="n")
    text(phon.data[,which(colnames(phon.data)==dim1)], 
         phon.data[,which(colnames(phon.data)==dim2)],
         labels=segments)
    }

#FUNCTION TO SUMMARIZE THE DISTANCES BETWEEN TWO SEGMENTS
phon.dist <- function(seg1, seg2){
    print(cbind(c("airflow", "larynx", "acoustic", "vocal tract shape"), 
                c(airflow.matrix[which(segments==seg1), which(segments==seg2)],
                  larynx.matrix[which(segments==seg1), which(segments==seg2)],
                  ac.matrix[which(segments==seg1), which(segments==seg2)],
                  vt.matrix[which(segments==seg1), which(segments==seg2)])))
    }    

#SAMPLE COMMANDS
phon.dist("p", "m")
phon.dist("p", "t")
phon.plot("ac.1", "ac.2")
phon.plot("vt.3", "vt.4")
phon.plot("oral", "nasal")
phon.plot("vfca", "larynx")


