## **Station Data Quality Review – Decisions**

## **1\. The Visit**

In my view, the first station that should be looked into is S05 because there are problems with the sensors at this station as well as with its geographical position. The purpose of installing stations is to collect data about the weather in certain areas. But regardless of whether all sensors work properly, it may still happen that the data collected would be useless.

The coordinates of S05 from stations.csv file are 39.570000 for latitude and \-104.895700 for longitude. On the other hand, the coordinates obtained from GPS data are at a distance of approximately 20.5 km from the registered coordinates. It can be inferred that either the registered coordinates are inaccurate or the station is functioning from another location.The technician should verify the physical location against the installation records and also check the GPS receiver and its configuration. Moreover, there are 451 humidity values above 100% recorded from station S05, which is impossible.

S05 should get preference over S02 and S07 since its problems concerning the location are raising the question whether it works on the territory of the required area at all. The first has a non-calibrated replacement of a pressure board, whereas the second has an anemometer of another company which was not calibrated upon installation. 

The same applies to them, though, the problem is more connected to the measuring process.

I would schedule the one hour of the technician's work at S05 as follows:

20 minutes: Location verification.

10 minutes: GPS receiver check.

20 minutes: Humidity sensor check.

10 minutes: Results and recommendations.

## **2\. Least Certain Call**

The KEEP option for S04's rainfall readings is one that I am uncertain of. In the maintenance log, it is noted that the rain gauge funnel was cleaned because leaves and part of a bird's nest had gotten inside the funnel. This same day, the readings for S04 three consecutive high rainfall readings of 11.0 mm, 11.2 mm and 11.2 mm at 16:10, 16:20 and 16:30 UTC. The readings returned to 0.0 mm at 16:40 UTC.
There are two possibilities here. Either water got into the funnel because of the leaves and was picked up by the sensor while the cleanup process occurred, or S04 really did have heavy rainfall. Since the readings went back to normal very soon after this, it was decided to use KEEP as opposed to the EXCLUDE option, since there isn't enough information to prove that these readings are faulty.

## 

## **3\. Where AI Was Wrong**

While processing the data, AI first thought that the GHI readings were extremely abnormal. But then I noticed that it was calculating the readings using UTC timestamps without factoring in the station’s local time zone. Then I processed the timestamps based on local time and checked the readings, which gave a much more realistic daily trend.  
One more example of my disagreement with AI was while setting the criteria of the checker code. The first proposal of AI was a static temperature range of \-40°C to 40°C. But this does not sound quite realistic since every station has its own geography and climate, and abnormal temperatures for one station may be normal for others. Thus, I proposed to use dynamic checking of temperatures based on every station’s data, surrounding readings and favorable weather. Static criteria should be used only for universally impossible values, like negative relative humidity or humidity above 100%.

## **4\. Next Year: 500 Stations**

In the case of a network having about 500 stations, I will work towards the automation of detection of significant abnormalities and provide a dashboard with charts for visual representation of the data. The next step will involve grouping of similar or repeating problems to see a pattern among them and give priority to these, removing other low-priority flags.  
There will be no deletion of any data without human intervention. Even though repeated or irrelevant information might not be considered while performing analysis, there should be no permanent deletion of such data from the original file.

**5\. By hand**  
![S04 Solar Noon Calculation](s04_solar_noon.jpg)
